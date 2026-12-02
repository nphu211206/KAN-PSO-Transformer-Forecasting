# -*- coding: utf-8 -*-
"""
tests/test_multivariate_coupling.py — Unit tests for multivariate load-thermal coupling architecture.
References:
  - IEEE C57.91-2011 & IEC 60076-7
  - Explorer M3-1 Technical Report
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.pso_tcwavkan import PSOTCWavKAN, CrossChannelPatchMixer, InstanceAdaptiveRouter
from models.revin import RevIN


class TestMultivariateLoadThermalCoupling:
    """Test suite verifying cross-channel mixing, gradient propagation, and Proposition 1 compliance."""

    def test_m_to_s_forward_and_gradient_propagation(self):
        """
        Verify M -> S (7 electrical load covariates -> 1 Top-Oil Temperature).
        CRITICAL CHECK: Gradients for load channels 0..5 MUST NOT be zero when optimizing OT loss!
        """
        B, L, H, C_in, C_out = 4, 96, 96, 7, 1
        model = PSOTCWavKAN(c_in=C_in, c_out=C_out, sl=L, pl=H, d_model=32, n_layers=2)

        x = torch.randn(B, L, C_in, requires_grad=True)
        y_true = torch.randn(B, H, C_out)

        y_pred = model(x)
        assert y_pred.shape == (B, H, C_out), f"Expected shape {(B, H, C_out)}, got {y_pred.shape}"

        loss = F.mse_loss(y_pred, y_true)
        loss.backward()

        assert x.grad is not None, "Input tensor received no gradient"

        # Check gradients for electrical load channels 0..5 (HUFL, HULL, MUFL, MULL, LUFL, LULL)
        load_grads = x.grad[:, :, 0:6]
        load_grad_norm = load_grads.abs().sum().item()

        assert load_grad_norm > 1e-5, (
            f"Channel decoupling bug detected! Electrical load channels 0..5 received zero "
            f"gradient feedback (norm={load_grad_norm}). Load covariates are not causally linked to OT!"
        )

        # Check gradient for OT channel 6
        ot_grad_norm = x.grad[:, :, 6].abs().sum().item()
        assert ot_grad_norm > 1e-5, f"OT channel received zero gradient: {ot_grad_norm}"

    def test_m_to_m_forward_pass_shape(self):
        """Verify M -> M (7 covariates -> 7 predictions) output shape."""
        B, L, H, C_in, C_out = 3, 96, 96, 7, 7
        model = PSOTCWavKAN(c_in=C_in, c_out=C_out, sl=L, pl=H, d_model=32)

        x = torch.randn(B, L, C_in)
        y_pred = model(x)
        assert y_pred.shape == (B, H, C_out)
        assert not torch.isnan(y_pred).any()

    def test_s_to_s_forward_pass_shape_and_2d_support(self):
        """Verify S -> S (univariate baseline) with both 3D and 2D tensor shapes."""
        B, L, H = 4, 96, 96
        model = PSOTCWavKAN(c_in=1, c_out=1, sl=L, pl=H, d_model=32)

        # 3D tensor: (B, L, 1) -> (B, H, 1)
        x_3d = torch.randn(B, L, 1)
        y_3d = model(x_3d)
        assert y_3d.shape == (B, H, 1)

        # 2D tensor: (B, L) -> (B, H)
        x_2d = torch.randn(B, L)
        y_2d = model(x_2d)
        assert y_2d.shape == (B, H)

    def test_proposition_1_linear_recovery_m_to_s(self):
        """
        Verify Proposition 1: When routing gate g(x) -> 0, PSOTCWavKAN collapses
        asymptotically to the Multi-Kernel DLinear baseline in M -> S.
        """
        B, L, H, C_in, C_out = 4, 96, 96, 7, 1
        model = PSOTCWavKAN(c_in=C_in, c_out=C_out, sl=L, pl=H, d_model=32)
        model.set_forced_gate(0.0)
        model.eval()

        x = torch.randn(B, L, C_in)

        with torch.no_grad():
            y_pred = model(x)

            # Reconstruct linear forecast directly from trend and seas_linear branches
            x_norm, stats = model.revin(x, mode="norm", return_stats=True)
            x_bc = x_norm.permute(0, 2, 1).reshape(B * C_in, L)
            x_tr, x_se = model.decomp(x_bc)

            y_tr_t = model.trend_linear(x_tr).view(B, C_in, H).permute(0, 2, 1)
            y_se_t = model.seas_linear(x_se).view(B, C_in, H).permute(0, 2, 1)

            y_tr = model.trend_channel(y_tr_t)
            y_se = model.seas_channel(y_se_t)

            y_lin_norm = y_tr + y_se
            y_lin_phys = model.revin(y_lin_norm, mode="denorm", stats=stats, target_slice=-1)

        diff = (y_pred - y_lin_phys).abs().max().item()
        assert diff < 1e-5, f"Proposition 1 violation in M -> S: diff was {diff}"

    def test_revin_target_slice_denormalization(self):
        """
        Verify RevIN target channel slicing accurately reconstructs target physical scale
        without broadcast explosion.
        """
        revin = RevIN(num_features=7, affine=True)
        x = torch.randn(4, 96, 7) * 15.0 + 45.0  # Physical scale

        x_norm, stats = revin(x, mode="norm", return_stats=True)

        # Slice OT (index -1) from normalized representation
        ot_norm = x_norm[:, :, -1:]
        ot_recon = revin(ot_norm, mode="denorm", stats=stats, target_slice=-1)

        diff = (x[:, :, -1:] - ot_recon).abs().max().item()
        assert diff < 1e-4, f"Target RevIN reconstruction error: {diff}"

    def test_cross_channel_patch_mixer(self):
        """Verify CrossChannelPatchMixer introduces inter-channel token coupling."""
        B, C, N, D = 2, 7, 12, 32
        mixer = CrossChannelPatchMixer(c_in=C, d_model=D)

        z = torch.randn(B, C, N, D)
        out = mixer(z)
        assert out.shape == (B, C, N, D)

        # Check energy exchange: perturbing channel 0 should alter channel 6
        z_mod = z.clone()
        z_mod[:, 0, :, :] += 10.0
        out_mod = mixer(z_mod)

        cross_diff = (out_mod[:, -1, :, :] - out[:, -1, :, :]).abs().sum().item()
        assert cross_diff > 1e-5, "CrossChannelPatchMixer channels are decoupled"

    def test_multi_channel_router(self):
        """Verify InstanceAdaptiveRouter maps multi-channel inputs to bounded gate g."""
        B, L, H, C_in, C_out = 4, 96, 96, 7, 1
        router = InstanceAdaptiveRouter(sl=L, pl=H, c_in=C_in, c_out=C_out)

        x = torch.randn(B, L, C_in)
        g = router(x)

        assert g.shape == (B, H, C_out)
        assert (g > 0.0).all() and (g < 1.0).all(), "Router gate values out of (0, 1) range"
