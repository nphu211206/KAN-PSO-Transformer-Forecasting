# -*- coding: utf-8 -*-
"""
tests/test_fft_head.py
Standalone unit tests for AdaptiveDualFFTHead (Feature F15).

Verifies:
  1. Isolated forward pass output shapes and tensor properties across configurations.
  2. Isolated backward pass and full gradient flow across all parameters and inputs.
  3. Real FFT / Inverse Real FFT support for both even (L=96, 336) and odd (L=95, 335) sequence lengths.
  4. Non-linear magnitude soft-thresholding shrinkage operator correctness.
  5. Harmonic phase preservation under spectral soft-shrinkage.
  6. Numerical stability under all-zero, constant DC, and extreme transient inputs.
  7. Convex fusion gate normalization and branch selection limits.
"""

import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.pso_tcwavkan import AdaptiveDualFFTHead


class TestAdaptiveDualFFTHead:
    """Comprehensive test suite for AdaptiveDualFFTHead."""

    @pytest.mark.parametrize("d_model,sl,pl,n_patches", [
        (16, 96, 48, 11),
        (32, 96, 96, 11),
        (32, 336, 96, 27),
        (64, 720, 720, 59),
    ])
    def test_forward_output_shape_and_finite(self, d_model, sl, pl, n_patches):
        """Verify output shape is (B, pl) and values are strictly finite without NaN/Inf."""
        head = AdaptiveDualFFTHead(d_model=d_model, sl=sl, pl=pl)
        head.eval()

        batch_size = 4
        z = torch.randn(batch_size, n_patches, d_model)
        x_seas = torch.randn(batch_size, sl)

        with torch.no_grad():
            out = head(z, x_seas)

        assert out.shape == (batch_size, pl)
        assert torch.isfinite(out).all()
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_backward_gradient_flow_to_all_parameters(self):
        """Verify backward pass propagates non-zero, finite gradients to all parameters and inputs."""
        d_model, sl, pl, n_patches = 32, 96, 48, 11
        head = AdaptiveDualFFTHead(d_model=d_model, sl=sl, pl=pl)
        head.train()

        z = torch.randn(2, n_patches, d_model, requires_grad=True)
        x_seas = torch.randn(2, sl, requires_grad=True)

        out = head(z, x_seas)
        loss = out.pow(2).mean()
        loss.backward()

        # Check gradients on inputs
        assert z.grad is not None and torch.isfinite(z.grad).all()
        assert x_seas.grad is not None and torch.isfinite(x_seas.grad).all()
        assert z.grad.abs().sum().item() > 0.0
        assert x_seas.grad.abs().sum().item() > 0.0

        # Check gradients on all registered parameters
        param_names = dict(head.named_parameters())
        expected_params = [
            "time_proj.weight",
            "time_proj.bias",
            "spectral_weight",
            "log_alpha",
            "freq_proj.weight",
            "freq_proj.bias",
            "gate_time",
            "gate_freq",
        ]
        for name in expected_params:
            assert name in param_names, f"Missing expected parameter: {name}"
            p = param_names[name]
            assert p.grad is not None, f"Gradient not computed for parameter {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient for parameter {name}"
            assert p.grad.abs().sum().item() > 0.0, f"Zero gradient for parameter {name}"

    @pytest.mark.parametrize("sl_odd,pl", [
        (95, 48),
        (101, 24),
        (335, 96),
        (719, 336),
    ])
    def test_odd_sequence_length_reconstruction(self, sl_odd, pl):
        """Verify Real-FFT and Inverse Real-FFT correctly reconstruct odd sequence lengths without dimension mismatch."""
        d_model = 16
        n_patches = 10
        head = AdaptiveDualFFTHead(d_model=d_model, sl=sl_odd, pl=pl)
        head.eval()

        z = torch.randn(2, n_patches, d_model)
        x_seas = torch.randn(2, sl_odd)

        with torch.no_grad():
            out = head(z, x_seas)

        assert out.shape == (2, pl)
        assert torch.isfinite(out).all()
        assert not torch.isnan(out).any()

    def test_soft_thresholding_shrinkage_operator(self):
        """Verify soft-thresholding shrinkage operator zeroing and linear offset behavior."""
        head = AdaptiveDualFFTHead(d_model=16, sl=96, pl=48)
        alpha = torch.tensor(1.5)

        # Magnitudes below alpha should be zeroed
        sub_alpha = torch.tensor([0.0, 0.5, 1.0, 1.49])
        assert torch.all(head._soft_threshold(sub_alpha, alpha) == 0.0)

        # Magnitudes above alpha should be shifted by alpha
        super_alpha = torch.tensor([2.0, 3.5, 5.0])
        expected = super_alpha - alpha
        assert torch.allclose(head._soft_threshold(super_alpha, alpha), expected, atol=1e-6)

        # Negative values (if passed) preserve sign
        neg_vals = torch.tensor([-3.0, -2.0, -1.0])
        res_neg = head._soft_threshold(neg_vals, alpha)
        assert res_neg[0].item() == pytest.approx(-1.5, abs=1e-6)
        assert res_neg[1].item() == pytest.approx(-0.5, abs=1e-6)
        assert res_neg[2].item() == 0.0

    def test_phase_preservation_under_shrinkage(self):
        """Verify soft-thresholding shrinkage preserves exact harmonic phase on non-zero components."""
        head = AdaptiveDualFFTHead(d_model=16, sl=96, pl=48, log_alpha=-1.0)
        head.eval()

        torch.manual_seed(42)
        x_seas = torch.randn(4, 96)

        with torch.no_grad():
            X_f = torch.fft.rfft(x_seas, dim=-1)
            W_complex = torch.view_as_complex(head.spectral_weight)
            X_filt = X_f * W_complex.unsqueeze(0)

            mag = torch.abs(X_filt)
            phase = torch.angle(X_filt)
            alpha = F.softplus(head.log_alpha)

            mag_shrunk = head._soft_threshold(mag, alpha)
            X_shrunk = torch.polar(mag_shrunk, phase)

            # For components where mag_shrunk > 0, angle must match phase exactly
            mask = mag_shrunk > 1e-5
            phase_recon = torch.angle(X_shrunk)
            phase_err = (phase_recon[mask] - phase[mask]).abs()

            assert phase_err.max().item() < 1e-6, (
                f"Phase preservation violated: max phase error = {phase_err.max().item():.2e}"
            )

    def test_all_zero_and_extreme_inputs(self):
        """Verify numerical stability on edge-case inputs: all-zeros, constant DC, and extreme values."""
        head = AdaptiveDualFFTHead(d_model=16, sl=96, pl=48)
        head.eval()

        # 1. All-zero input
        z_zero = torch.zeros(2, 10, 16)
        x_zero = torch.zeros(2, 96)
        with torch.no_grad():
            out_zero = head(z_zero, x_zero)
        assert torch.isfinite(out_zero).all()
        assert not torch.isnan(out_zero).any()

        # 2. Constant DC input
        z_dc = torch.full((2, 10, 16), 5.0)
        x_dc = torch.full((2, 96), 5.0)
        with torch.no_grad():
            out_dc = head(z_dc, x_dc)
        assert torch.isfinite(out_dc).all()
        assert not torch.isnan(out_dc).any()

        # 3. Extreme transient inputs
        z_ext = torch.randn(2, 10, 16) * 1e4
        x_ext = torch.randn(2, 96) * 1e4
        with torch.no_grad():
            out_ext = head(z_ext, x_ext)
        assert torch.isfinite(out_ext).all()
        assert not torch.isnan(out_ext).any()

    def test_fusion_gating_convex_normalization(self):
        """Verify time/frequency gating weights normalize to a valid convex combination."""
        head = AdaptiveDualFFTHead(d_model=16, sl=96, pl=48)
        head.eval()

        # Default gates are 0.0 -> sigmoid(0.0) = 0.5
        w_t = torch.sigmoid(head.gate_time).item()
        w_f = torch.sigmoid(head.gate_freq).item()
        norm = w_t + w_f + 1e-6
        eff_wt = w_t / norm
        eff_wf = w_f / norm

        assert abs(eff_wt + eff_wf - 1.0) < 1e-5
        assert abs(eff_wt - 0.5) < 1e-4
        assert abs(eff_wf - 0.5) < 1e-4

        # Asymptotic branch dominance test
        z = torch.randn(2, 10, 16)
        x_seas = torch.randn(2, 96)

        # Force gate_time -> +20, gate_freq -> -20 (pure time branch)
        head.gate_time.data.fill_(20.0)
        head.gate_freq.data.fill_(-20.0)
        with torch.no_grad():
            out_time_dom = head(z, x_seas)
            pure_time = head.time_proj(z.mean(dim=1))
        assert torch.allclose(out_time_dom, pure_time, atol=1e-4)
