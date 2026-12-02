# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f08_ieee_physics.py
Feature 8: IEEE Std C57.91-2011 / IEC 60076-7 Physical Alignment & Thermal Regularization.

Verifies:
  1. Arrhenius Relative Insulation Aging Acceleration Factor V calibration (E_A / R = 15,000 K) vs Montsinger rule.
  2. Thermal inertia regularization loss penalizing non-physical rate-of-change steps.
  3. End-to-end differentiability and valid gradient flow through composite MSE + physics loss.
  4. Top-Oil to Hot-Spot Temperature rise coupling according to IEEE Std C57.91 Clause 7.
  5. Quantitative Dynamic Thermal Rating (DTR) alert classification metrics and cumulative aging error.
  6. Numerical stability and guard against unphysical boundary temperatures.
"""

from typing import Dict, Any
import numpy as np
import pytest
import torch
import torch.nn as nn

from tests.e2e.conftest import compute_arrhenius_aging


class ThermalInertiaLoss(nn.Module):
    """
    Physics-informed thermal inertia regularization loss.
    Enforces maximum physical rate-of-change bounds (dot_theta_max) on transformer temperature forecasts:
      L_phys = 1/(H-1) * sum_{t=1}^{H-1} max(0, |(y_{t+1} - y_t)/dt| - dot_theta_max)^2
    """

    def __init__(self, dot_theta_max: float = 2.0, dt_hours: float = 1.0) -> None:
        super().__init__()
        self.dot_theta_max = float(dot_theta_max)
        self.dt_hours = float(dt_hours)

    def forward(self, y_pred: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        y_pred : torch.Tensor
            Forecast tensor of shape (B, H, 1) or (B, H).
        """
        if y_pred.ndim == 3:
            y = y_pred.squeeze(-1)  # (B, H)
        else:
            y = y_pred

        delta_y = torch.abs(y[:, 1:] - y[:, :-1]) / self.dt_hours
        excess = torch.clamp(delta_y - self.dot_theta_max, min=0.0)
        return torch.mean(excess ** 2)


def test_f08_arrhenius_activation_energy_calibration(deterministic_seed):
    """
    Verify that Relative Insulation Aging Acceleration Factor V follows canonical
    IEEE Std C57.91-2011 Clause 5 with E_A / R = 15,000 K, T_ref = 110 deg C (383.15 K),
    and strictly diverges from Montsinger's empirical doubling rule.
    """
    temps = np.array([50.0, 80.0, 110.0, 120.0, 140.0], dtype=np.float64)

    v_arrhenius = compute_arrhenius_aging(temps)
    v_montsinger = 2.0 ** ((temps - 98.0) / 6.0)

    # 1. Reference condition: at 110 deg C, V is identically unity
    v_110 = float(compute_arrhenius_aging(110.0))
    assert abs(v_110 - 1.0000) < 1e-5, f"Expected V(110)=1.0, got {v_110}"

    # 2. Sub-reference condition: at 80 deg C, aging is negligible (< 0.05)
    v_80 = float(compute_arrhenius_aging(80.0))
    assert v_80 < 0.05, f"Expected V(80) < 0.05, got {v_80}"
    assert abs(v_80 - 0.0353) < 0.01, f"Expected V(80) ~ 0.0353, got {v_80}"

    # 3. Moderate overload condition: at 120 deg C, aging doubles and exceeds 2.0 (IEEE C57.91: ~2.707)
    v_120 = float(compute_arrhenius_aging(120.0))
    assert abs(v_120 - 2.707) < 0.05, f"Expected V(120) ~ 2.707, got {v_120}"
    assert v_120 > 2.0, f"Expected V(120) > 2.0, got {v_120}"

    # 4. Extreme thermal excursion: at 140 deg C, aging factor > 12.0 (IEEE C57.91: ~17.16)
    v_140 = float(compute_arrhenius_aging(140.0))
    assert v_140 > 12.0, f"Expected V(140) > 12.0, got {v_140}"
    assert abs(v_140 - 17.16) < 0.20, f"Expected V(140) ~ 17.16, got {v_140}"

    # 5. Divergence from Montsinger's rule: Montsinger(140) = 2^(42/6) = 128.0
    mont_140 = float(v_montsinger[-1])
    assert abs(mont_140 - 128.0) < 1e-3, f"Expected Montsinger(140) == 128.0, got {mont_140}"
    assert abs(v_140 - mont_140) > 5.0, f"Arrhenius must diverge from Montsinger at 140 deg C"

    # 6. Monotonicity: dV/dTheta_H > 0 strictly across all sampled temperatures
    assert np.all(np.diff(v_arrhenius) > 0.0), "Aging acceleration factor must be strictly monotonically increasing"


def test_f08_thermal_inertia_regularization_loss_computation(test_device):
    """
    Validate the physics-informed thermal inertia regularization loss enforcing
    physical rate-of-change boundaries (dot_theta_max = 2.0 deg C/h) under smooth
    vs unphysical temperature steps.
    """
    loss_fn = ThermalInertiaLoss(dot_theta_max=2.0, dt_hours=1.0).to(test_device)

    # 1. Smooth physical predictions: hourly rate <= 0.5 deg C/h
    # Linear ramp over 16 steps from 70.0 to 77.5 (0.5 deg C per step)
    smooth_steps = torch.linspace(70.0, 77.5, 16, device=test_device).unsqueeze(0).repeat(2, 1).unsqueeze(-1)
    loss_smooth = loss_fn(smooth_steps)
    assert loss_smooth.item() == 0.0, f"Smooth physical ramp must incur 0 penalty, got {loss_smooth.item()}"

    # 2. Spiky unphysical predictions: sudden 15 deg C/h oscillations
    spiky_steps = smooth_steps.clone()
    spiky_steps[:, 4, 0] += 15.0  # +15 deg C spike at step 4
    loss_spiky = loss_fn(spiky_steps)
    assert loss_spiky.item() > 10.0, f"Severe spiky prediction must incur penalty > 10.0, got {loss_spiky.item()}"

    # 3. Translational invariance: uniform steady-state offset does not alter inertia rate penalty
    offset_steps = smooth_steps + 20.0
    loss_offset = loss_fn(offset_steps)
    assert abs(loss_smooth.item() - loss_offset.item()) < 1e-6, "Thermal inertia loss must be translation invariant"


def test_f08_differentiability_and_gradient_flow_through_physics_loss(model_factory, test_device):
    """
    Ensure composite loss L_total = L_MSE + lambda_phys * L_phys is end-to-end
    differentiable and backpropagates valid gradients to all model parameters.
    """
    model = model_factory(seq_len=32, pred_len=16, c_in=7)
    loss_phys_fn = ThermalInertiaLoss(dot_theta_max=2.0, dt_hours=1.0).to(test_device)
    loss_mse_fn = nn.MSELoss()

    # Synthetic batch of size B=2, L=32, C=7
    x = torch.randn(2, 32, 7, device=test_device, requires_grad=False)
    y_true = torch.randn(2, 16, 1, device=test_device)

    # Forward pass
    pred = model(x)
    if isinstance(pred, tuple):
        pred = pred[0]
    if pred.ndim == 2:
        pred = pred.unsqueeze(-1)

    l_mse = loss_mse_fn(pred, y_true)
    l_phys = loss_phys_fn(pred)
    l_total = l_mse + 0.05 * l_phys

    assert torch.isfinite(l_total), "Total loss must be finite"
    assert l_total.item() > 0.0, "Total loss must be positive"

    # Backward pass
    l_total.backward()

    # Verify all trainable parameters receive non-null, finite gradients
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable_params) > 0, "Model must have trainable parameters"
    for p in trainable_params:
        assert p.grad is not None, "Parameter grad cannot be None"
        assert torch.all(torch.isfinite(p.grad)), "Parameter grad must be strictly finite"


def test_f08_top_oil_to_hot_spot_thermal_coupling(synthetic_transformer_telemetry):
    """
    Verify mathematical coupling between Top-Oil Temperature (Theta_OT) and
    Hot-Spot Temperature (Theta_HST) via IEEE Std C57.91-2011 Clause 7:
      Delta_Theta_H = Delta_Theta_H,rated * (K_L)^(2m)
    """
    telemetry = synthetic_transformer_telemetry
    df = telemetry["dataframe"]

    delta_h_rated = 25.0
    m_exp = 0.8

    # Analytical verification on discrete load regimes
    def delta_h(kl):
        return delta_h_rated * (kl ** (2.0 * m_exp))

    assert abs(delta_h(0.0) - 0.0) < 1e-5, "Zero load must produce zero hot-spot rise"
    assert abs(delta_h(1.0) - 25.0) < 1e-5, "Nominal load must produce rated hot-spot rise (25.0 C)"
    assert abs(delta_h(1.4) - 42.87) < 0.1, f"Overload K_L=1.4 must produce ~42.87 C rise, got {delta_h(1.4)}"

    # Evaluate across telemetry dataset
    theta_o = df["Theta_O"].values
    theta_h_true = df["Theta_H"].values
    k_l = df["K_L"].values

    theta_h_calc = theta_o + delta_h(k_l)
    max_coupling_error = float(np.max(np.abs(theta_h_calc - theta_h_true)))
    assert max_coupling_error < 1.0, f"Hot-spot coupling deviation must be < 1.0 C, got {max_coupling_error}"


def test_f08_dtr_dynamic_thermal_rating_alert_metrics(synthetic_transformer_telemetry):
    """
    Verify quantitative evaluation of Dynamic Thermal Rating (DTR) alert
    classification and cumulative insulation aging error percentage.
    """
    telemetry = synthetic_transformer_telemetry
    df = telemetry["dataframe"]
    theta_h = df["Theta_H"].values
    v_true = telemetry["aging_factor_v"]

    crit_threshold = 80.0  # DTR alarm threshold in deg C (triggers on high-temperature excursions)
    true_alerts = (theta_h >= crit_threshold).astype(int)
    assert np.sum(true_alerts) > 0, "Telemetry must contain at least one true thermal alert"

    # 1. Accurate forecast: small Gaussian noise sigma=0.5 deg C
    rng = np.random.RandomState(42)
    theta_h_acc = theta_h + rng.normal(0, 0.5, size=len(theta_h))
    acc_alerts = (theta_h_acc >= crit_threshold).astype(int)

    tp_acc = int(np.sum((true_alerts == 1) & (acc_alerts == 1)))
    fp_acc = int(np.sum((true_alerts == 0) & (acc_alerts == 1)))
    fn_acc = int(np.sum((true_alerts == 1) & (acc_alerts == 0)))
    f1_acc = (2.0 * tp_acc) / max(1, (2.0 * tp_acc + fp_acc + fn_acc))

    v_acc = compute_arrhenius_aging(theta_h_acc)
    aging_err_acc = ((np.sum(v_acc) - np.sum(v_true)) / np.sum(v_true)) * 100.0

    assert f1_acc >= 0.90, f"Accurate forecast DTR alert F1 must be >= 0.90, got {f1_acc}"
    assert abs(aging_err_acc) < 15.0, f"Accurate forecast aging error must be < 15%, got {aging_err_acc:.2f}%"

    # 2. Degraded baseline: systematic -5.0 deg C underprediction causing severe exponential aging underestimation
    theta_h_under = theta_h - 5.0
    under_alerts = (theta_h_under >= crit_threshold).astype(int)

    tp_under = int(np.sum((true_alerts == 1) & (under_alerts == 1)))
    fp_under = int(np.sum((true_alerts == 0) & (under_alerts == 1)))
    fn_under = int(np.sum((true_alerts == 1) & (under_alerts == 0)))
    f1_under = (2.0 * tp_under) / max(1, (2.0 * tp_under + fp_under + fn_under))

    v_under = compute_arrhenius_aging(theta_h_under)
    aging_err_under = ((np.sum(v_under) - np.sum(v_true)) / np.sum(v_true)) * 100.0

    assert f1_under < 0.75, f"Under-predicted baseline alert F1 should degrade (< 0.75), got {f1_under}"
    assert abs(aging_err_under) > 35.0, f"Under-predicted aging error should exceed 35%, got {aging_err_under:.2f}%"


def test_f08_unphysical_temperature_boundary_guard():
    """
    Verify that unphysical boundary temperatures (-273.15 deg C, runaway 250 deg C)
    are handled safely without unhandled NaN/Inf exceptions.
    """
    # 1. Absolute zero boundary: -273.15 deg C -> T_kelvin = 0.0 K
    t_zero = torch.tensor([-273.15])
    v_zero = compute_arrhenius_aging(t_zero)
    assert not torch.isnan(v_zero), "Absolute zero must not produce NaN"
    assert v_zero.item() == 0.0 or torch.isfinite(v_zero), f"Expected 0.0 or finite, got {v_zero}"

    # 2. Sub-absolute zero input handled safely
    t_sub = torch.tensor([-300.0])
    v_sub = compute_arrhenius_aging(t_sub)
    assert not torch.isnan(v_sub), "Sub-zero input must not crash with NaN"

    # 3. High-temperature excursion: 250 deg C
    t_high = torch.tensor([250.0])
    v_high = compute_arrhenius_aging(t_high)
    assert torch.isfinite(v_high), f"High temperature must produce finite float, got {v_high}"
    assert v_high.item() > 1000.0, f"250 deg C aging factor should be massive (>1000), got {v_high.item()}"
