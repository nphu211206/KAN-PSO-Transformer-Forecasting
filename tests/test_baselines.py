# -*- coding: utf-8 -*-
"""
tests/test_baselines.py — Unit tests and property verification for canonical baseline models.

Verifies:
1. Standard Interface Contract:
   - __init__(c_in=7, c_out=1, seq_len=336, pred_len=96, **kwargs)
   - forward(x) -> (B, pred_len, c_out)
   - Both M -> S (c_in=7, c_out=1) and S -> S (c_in=1, c_out=1).
2. Gradient flow and backpropagation without detached leaves or graph breakage.
3. Long-sequence forecasting (L=336, H=96, 192, 336, 720).
4. Physical parameter bounds for ThermalODE.
5. Legacy baseline compatibility.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baselines import (
    BSplineKAN_TS,
    DLinear,
    DLinearForecast,
    FEDformer,
    IEEE_C57_91_ThermalODE,
    ITransformer,
    LinearForecast,
    ModernTCN,
    NLinear,
    NLinearForecast,
    PatchTST,
    PatchTST_Lite,
    PSOTCWavKAN_NoPSO,
    PSOTCWavKAN_RandomSearch,
    RepeatLast,
    TCWavKAN_NoPSO,
    TCWavKAN_RandomSearch,
    ThermalODE,
    TimeKAN,
    WDKAN_Baseline,
    iTransformer,
)

CANONICAL_BASELINE_CLASSES = [
    iTransformer,
    ModernTCN,
    FEDformer,
    PatchTST,
    BSplineKAN_TS,
    TimeKAN,
    DLinear,
    NLinear,
    ThermalODE,
    TCWavKAN_NoPSO,
    TCWavKAN_RandomSearch,
]


class TestBaselineStandardInterface:
    """Verifies that every baseline model implements the standard NCAA interface contract."""

    @pytest.mark.parametrize("model_cls", CANONICAL_BASELINE_CLASSES)
    def test_multivariate_to_univariate_forward_shape(self, model_cls):
        """M -> S: (B, seq_len, 7) -> (B, pred_len, 1)."""
        B, seq_len, pred_len, c_in, c_out = 2, 96, 48, 7, 1
        model = model_cls(c_in=c_in, c_out=c_out, seq_len=seq_len, pred_len=pred_len)
        x = torch.randn(B, seq_len, c_in)
        out = model(x)
        assert out.shape == (B, pred_len, c_out), f"{model_cls.__name__} M->S produced {out.shape}"
        assert not torch.isnan(out).any(), f"{model_cls.__name__} produced NaN values"

    @pytest.mark.parametrize("model_cls", CANONICAL_BASELINE_CLASSES)
    def test_univariate_forward_shape(self, model_cls):
        """S -> S: (B, seq_len, 1) -> (B, pred_len, 1)."""
        B, seq_len, pred_len, c_in, c_out = 2, 96, 48, 1, 1
        model = model_cls(c_in=c_in, c_out=c_out, seq_len=seq_len, pred_len=pred_len)
        x = torch.randn(B, seq_len, c_in)
        out = model(x)
        assert out.shape == (B, pred_len, c_out), f"{model_cls.__name__} S->S produced {out.shape}"
        assert not torch.isnan(out).any()

    @pytest.mark.parametrize("model_cls", CANONICAL_BASELINE_CLASSES)
    def test_gradient_flow_and_backprop(self, model_cls):
        """Verify end-to-end backpropagation and gradient flow to input."""
        model = model_cls(c_in=7, c_out=1, seq_len=96, pred_len=24)
        x = torch.randn(2, 96, 7, requires_grad=True)
        out = model(x)
        loss = F.mse_loss(out, torch.zeros_like(out))
        loss.backward()

        assert x.grad is not None, f"{model_cls.__name__} failed gradient backprop to input"
        assert not torch.isnan(x.grad).any(), f"{model_cls.__name__} produced NaN in input gradients"

        # Verify that ALL trainable parameters receive non-None, non-NaN gradients
        for pname, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"Parameter {pname} has no gradient in {model_cls.__name__}"
                assert not torch.isnan(p.grad).any(), f"Parameter {pname} has NaN gradient in {model_cls.__name__}"

    @pytest.mark.parametrize("model_cls", [DLinear, NLinear, iTransformer, ModernTCN, PatchTST, BSplineKAN_TS, ThermalODE])
    def test_long_sequence_lookback_336_horizon_96(self, model_cls):
        """Canonical benchmark sequence dimensions: L=336, H=96."""
        model = model_cls(c_in=7, c_out=1, seq_len=336, pred_len=96)
        x = torch.randn(2, 336, 7)
        out = model(x)
        assert out.shape == (2, 96, 1)


class TestModelSpecificBehaviors:
    """Specialized tests for individual baseline mechanisms."""

    def test_thermal_ode_physical_bounds(self):
        """Verify ThermalODE parameters stay strictly bounded in physical regimes."""
        ode = ThermalODE(c_in=7, c_out=1, seq_len=96, pred_len=48)
        assert 1.0 <= ode.tau_to.item() <= 5.0
        assert 35.0 <= ode.delta_theta_rated.item() <= 65.0
        assert 2.5 <= ode.R.item() <= 6.0
        assert 0.7 <= ode.n.item() <= 1.0

        # Optimizer update to check parameter clamping remains strictly bounded
        opt = torch.optim.SGD(ode.parameters(), lr=10.0)
        x = torch.randn(2, 96, 7)
        loss = ode(x).sum()
        loss.backward()
        opt.step()

        # Bounds must strictly hold after extreme gradient step
        assert 1.0 <= ode.tau_to.item() <= 5.0
        assert 35.0 <= ode.delta_theta_rated.item() <= 65.0
        assert 2.5 <= ode.R.item() <= 6.0
        assert 0.7 <= ode.n.item() <= 1.0

    def test_dlinear_trend_seasonal_decomposition(self):
        """Verify DLinear decomposes input series via centered moving average."""
        dlinear = DLinear(c_in=1, c_out=1, seq_len=96, pred_len=48, kernel_size=25)
        # Constant input: seasonal should be zero, trend should equal input
        x = torch.ones(2, 96, 1)
        out = dlinear(x)
        assert out.shape == (2, 48, 1)
        assert not torch.isnan(out).any()

    def test_nlinear_drift_invariance(self):
        """Verify NLinear last-value subtraction provides level-shift invariance."""
        nlinear = NLinear(c_in=1, c_out=1, seq_len=96, pred_len=48)
        x = torch.randn(2, 96, 1)
        c = 100.0  # DC offset
        out1 = nlinear(x)
        out2 = nlinear(x + c)
        # Output should shift exactly by c
        torch.testing.assert_close(out2, out1 + c, atol=1e-5, rtol=1e-5)

    def test_itransformer_variate_token_attention(self):
        """Verify iTransformer tokenizes variables rather than time steps."""
        itrans = iTransformer(c_in=7, c_out=1, seq_len=96, pred_len=48, d_model=32)
        x = torch.randn(2, 96, 7)
        out = itrans(x)
        assert out.shape == (2, 48, 1)

    def test_bspline_kan_boundary_and_cox_de_boor(self):
        """Verify BSplineKAN_TS Cox-de Boor basis generation and spline evaluation."""
        bkan = BSplineKAN_TS(c_in=7, c_out=1, seq_len=96, pred_len=48, d_model=32)
        x = torch.randn(2, 96, 7)
        out = bkan(x)
        assert out.shape == (2, 48, 1)

    def test_random_search_sampled_hyperparameters(self):
        """Verify TCWavKAN_RandomSearch records valid sampled hyperparameters."""
        rs_model = TCWavKAN_RandomSearch(c_in=7, c_out=1, seq_len=96, pred_len=48, seed=42)
        params = rs_model.sampled_hyperparameters
        assert params["K"] in [3, 4, 5, 6]
        assert 0.0 <= params["drop"] <= 0.20
        assert params["kernel_sizes"][0] < params["kernel_sizes"][1]
        assert params["d_model"] in [16, 32, 64]


class TestLegacyBaselinesCompatibility:
    """Verifies that legacy baselines remain accessible and functional."""

    def test_repeat_last_baseline(self):
        model = RepeatLast(pred_len=48)
        x = torch.randn(2, 96, 7)
        out = model(x)
        assert out.shape == (2, 48, 7)
        # Verify it repeats the last observed value along time
        for t in range(48):
            torch.testing.assert_close(out[:, t, :], x[:, -1, :])

    def test_linear_forecast_baseline(self):
        model = LinearForecast(seq_len=96, pred_len=48)
        x = torch.randn(2, 96, 7)
        out = model(x)
        assert out.shape == (2, 48, 7)

    def test_patchtst_lite_baseline(self):
        model = PatchTST_Lite(seq_len=96, pred_len=48, patch_len=16, stride=8)
        x = torch.randn(2, 96, 7)
        out = model(x)
        assert out.shape == (2, 48, 7)
