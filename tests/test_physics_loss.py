# -*- coding: utf-8 -*-
"""
tests/test_physics_loss.py — Unit tests for IEEE Std C57.91-2011 & IEC 60076-7 thermal physics.
References:
  - IEEE Std C57.91-2011 Clause 5, 7
  - IEC 60076-7 Clause 8
  - Spec Miner M3-3 Technical Report
"""

import math
import pytest
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.physics_loss import (
    IEEE_C57_91_Constants,
    compute_load_ratio,
    calculate_hotspot_temperature,
    calculate_relative_aging_rate,
    calculate_montsinger_aging_rate,
    ThermalInertiaLoss,
    evaluate_dtr_metrics,
)


class TestThermalPhysicsModules:
    """Test suite verifying IEEE C57.91 thermal dynamics, Arrhenius aging, and DTR metrics."""

    def test_ieee_constants(self):
        """Verify standardized physical constants match IEEE C57.91-2011 and IEC 60076-7."""
        assert IEEE_C57_91_Constants.ARRHENIUS_B_DEFAULT == 15000.0, "Arrhenius constant must be 15,000 K"
        assert IEEE_C57_91_Constants.T_REF_DEFAULT == 110.0, "Reference temperature must be 110 C"
        assert IEEE_C57_91_Constants.DELTA_THETA_HR_DEFAULT == 28.0, "Rated hot-spot rise must be 28.0 C"
        assert IEEE_C57_91_Constants.DELTA_THETA_OR_DEFAULT == 55.0, "Rated top-oil rise must be 55.0 C"
        assert IEEE_C57_91_Constants.LOSS_RATIO_R_DEFAULT == 3.5
        assert IEEE_C57_91_Constants.OIL_EXPONENT_X_DEFAULT == 0.8
        assert IEEE_C57_91_Constants.WINDING_EXPONENT_Y_DEFAULT == 1.6

    def test_compute_load_ratio(self):
        """Verify composite per-unit load ratio K calculation from 6 electrical covariates."""
        B, L, C = 4, 96, 6
        covariates = torch.randn(B, L, C).abs() + 0.1

        k = compute_load_ratio(covariates)
        assert k.shape == (B, L)
        assert (k >= 0.0).all(), "Load ratio K must be non-negative"

        # Explicit quadrature check
        s_manual = torch.sqrt(torch.sum(covariates ** 2, dim=-1) + 1e-8)
        k_explicit = compute_load_ratio(covariates, rated_load=10.0)
        assert torch.allclose(k_explicit, s_manual / 10.0, atol=1e-5)

    def test_hotspot_temperature_calculation(self):
        """Verify Theta_HST = Theta_OT + DeltaTheta_H,R * K^y."""
        ot = torch.tensor([50.0, 70.0, 80.0])

        # Test at zero load (K = 0): HST == OT
        k_zero = torch.tensor([0.0, 0.0, 0.0])
        hst_zero = calculate_hotspot_temperature(ot, k_zero, delta_theta_hr=28.0, y=1.6)
        assert torch.allclose(hst_zero, ot), "At K=0, Hot-Spot Temperature must equal Top-Oil Temperature"

        # Test at rated load (K = 1.0): HST == OT + 28.0 C
        k_rated = torch.tensor([1.0, 1.0, 1.0])
        hst_rated = calculate_hotspot_temperature(ot, k_rated, delta_theta_hr=28.0, y=1.6)
        assert torch.allclose(hst_rated, ot + 28.0), "At K=1.0, Hot-Spot rise must equal DeltaTheta_H,R (28.0 C)"

        # Test at 1.2 per-unit overload
        k_over = torch.tensor([1.2])
        hst_over = calculate_hotspot_temperature(torch.tensor([80.0]), k_over, delta_theta_hr=28.0, y=1.6)
        expected_rise = 28.0 * (1.2 ** 1.6)
        assert torch.allclose(hst_over, torch.tensor([80.0 + expected_rise]), atol=1e-4)

    def test_arrhenius_relative_aging_rate_at_110c(self):
        """
        Verify Arrhenius Relative Aging Acceleration Factor V:
        CRITICAL NORM: At Theta_HST = 110.0 C, V MUST EQUAL 1.0 EXACTLY.
        """
        hst_110 = torch.tensor([110.0])
        v_110 = calculate_relative_aging_rate(hst_110, b_const=15000.0, t_ref=110.0)
        assert abs(v_110.item() - 1.0) < 1e-6, f"Arrhenius V at 110 C must be 1.0, got {v_110.item()}"

    def test_arrhenius_aging_rate_table_values(self):
        """Verify Arrhenius relative aging rates match Table 1 authoritative physical values."""
        # 98 C: V ~ 0.2820
        v_98 = calculate_relative_aging_rate(torch.tensor([98.0])).item()
        assert abs(v_98 - 0.2820) < 1e-3, f"Expected V(98C) ~ 0.2820, got {v_98}"

        # 120 C: V ~ 2.7068
        v_120 = calculate_relative_aging_rate(torch.tensor([120.0])).item()
        assert abs(v_120 - 2.7068) < 1e-3, f"Expected V(120C) ~ 2.7068, got {v_120}"

        # 140 C: V ~ 17.1626
        v_140 = calculate_relative_aging_rate(torch.tensor([140.0])).item()
        assert abs(v_140 - 17.1626) < 1e-2, f"Expected V(140C) ~ 17.16, got {v_140}"

    def test_montsinger_aging_rate(self):
        """Verify Montsinger 6-degree doubling law (V = 2^((Theta - 98)/6))."""
        assert abs(calculate_montsinger_aging_rate(torch.tensor([98.0])).item() - 1.0) < 1e-6
        assert abs(calculate_montsinger_aging_rate(torch.tensor([104.0])).item() - 2.0) < 1e-6
        assert abs(calculate_montsinger_aging_rate(torch.tensor([110.0])).item() - 4.0) < 1e-6

    def test_thermal_inertia_loss_differentiability_and_residuals(self):
        """Verify ThermalInertiaLoss computes autograd differentiable scalar loss."""
        B, H = 4, 96
        loss_fn = ThermalInertiaLoss(tau_o=2.0, delta_theta_or=55.0, r=3.5, x=0.8, dt=1.0)

        pred_ot = torch.randn(B, H, requires_grad=True)
        load_ratio = torch.rand(B, H).abs() * 0.8
        prev_ot = torch.randn(B, 1)

        loss = loss_fn(
            pred_ot=pred_ot,
            load_ratio=load_ratio,
            prev_ot=prev_ot,
            mu_ot=40.0,
            sigma_ot=15.0,
        )

        assert loss.ndim == 0, "Loss must be scalar"
        assert loss.item() >= 0.0, "Loss must be non-negative"
        assert not torch.isnan(loss), "Loss contains NaN"

        loss.backward()
        assert pred_ot.grad is not None
        assert (pred_ot.grad.abs().sum().item() > 0.0), "Physics loss produced zero gradient"

    def test_thermal_inertia_loss_exact_ode_equilibrium(self):
        """Verify loss approaches 0 when trajectory exactly satisfies steady-state equilibrium."""
        loss_fn = ThermalInertiaLoss(tau_o=2.0, delta_theta_or=55.0, r=3.5, x=0.8, dt=1.0, theta_a=20.0)

        # Equilibrium state at constant K = 1.0:
        # DeltaTheta_{o,U} = 55.0 * ((1^2 * 3.5 + 1)/(3.5 + 1))^0.8 = 55.0 C
        # Theta_OT = Theta_A + DeltaTheta_{o,U} = 20.0 + 55.0 = 75.0 C
        # dTheta_OT / dt = 0.0 -> residual = 0.0
        k_const = torch.full((1, 10), 1.0)
        ot_eq_celsius = torch.full((1, 10), 75.0)

        # In normalized coordinates with mu=40, sigma=10:
        # ot_norm = (75 - 40) / 10 = 3.5
        ot_norm = (ot_eq_celsius - 40.0) / 10.0
        prev_ot_norm = ot_norm[:, :1]

        loss = loss_fn(
            pred_ot=ot_norm,
            load_ratio=k_const,
            prev_ot=prev_ot_norm,
            mu_ot=40.0,
            sigma_ot=10.0,
            ambient_temp=torch.full((1, 10), 20.0),
        )

        assert loss.item() < 1e-8, f"Equilibrium trajectory had non-zero loss: {loss.item()}"

    def test_evaluate_dtr_metrics(self):
        """Verify evaluate_dtr_metrics computes correct classification and regression metrics."""
        pred_ot = np.array([85.0, 92.0, 95.0, 88.0, 106.0])
        true_ot = np.array([84.0, 91.0, 89.0, 87.0, 107.0])
        load_ratio = np.array([0.8, 1.0, 1.1, 0.9, 1.3])

        metrics = evaluate_dtr_metrics(
            pred_ot=pred_ot,
            true_ot=true_ot,
            load_ratio=load_ratio,
            ot_alert_thresh=90.0,
            hst_alert_thresh=110.0,
        )

        # Check expected metric keys
        expected_keys = [
            "dtr_precision_ot", "dtr_recall_ot", "dtr_f1_ot",
            "dtr_precision_hst", "dtr_recall_hst", "dtr_f1_hst",
            "mae_ot_celsius", "rmse_ot_celsius",
            "mae_hst_celsius", "rmse_hst_celsius",
            "aging_mape_percent", "aging_lol_error_percent",
        ]
        for key in expected_keys:
            assert key in metrics, f"Missing metric key: {key}"
            assert not math.isnan(metrics[key]), f"Metric {key} is NaN"

        # Check temperature error
        expected_mae_ot = float(np.mean(np.abs(pred_ot - true_ot)))
        assert abs(metrics["mae_ot_celsius"] - expected_mae_ot) < 1e-5

        # Check precision/recall bounds
        assert 0.0 <= metrics["dtr_precision_ot"] <= 1.0
        assert 0.0 <= metrics["dtr_recall_ot"] <= 1.0
        assert 0.0 <= metrics["dtr_f1_ot"] <= 1.0
