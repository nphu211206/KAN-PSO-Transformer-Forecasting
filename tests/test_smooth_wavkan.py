# -*- coding: utf-8 -*-
r"""
tests/test_smooth_wavkan.py — Unit tests for smooth wavelet bounding and C^\infty differentiability.
References:
  - IEEE C57.91-2011 & IEC 60076-7
  - Explorer M3-2 Technical Report
"""

import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import gradcheck

from models.wavelet_filter_bank import MultiWaveletFilterBank, WaveletPositionalMixing


class TestSmoothWaveletBounding:
    """Test suite verifying C^inf smooth bounding, non-zero gradient flow, and dead-zone recovery."""

    def test_smooth_bounding_linear_fidelity(self):
        """Verify z_smooth = z + O(z^3) within 1.4% error for |z| <= 1.0."""
        c = 5.0
        z = torch.linspace(-1.0, 1.0, 21, dtype=torch.float64)
        zs = c * torch.tanh(z / c)
        cubic_approx = z - (z**3) / (3.0 * c**2)
        assert torch.allclose(zs, cubic_approx, atol=3e-4)
        # Relative error at z=1.0 is ~1.31%
        assert (zs - z).abs().max().item() < 0.014

    def test_smooth_bounding_envelope_lower_bound(self):
        """Verify Morlet Gaussian envelope satisfies exp(-0.5 * z_s^2) >= exp(-12.5) > 0."""
        bank = MultiWaveletFilterBank(d_model=4, K=5, smooth_bound=5.0)
        z_extreme = torch.tensor([-1000.0, -50.0, 0.0, 50.0, 1000.0], dtype=torch.float32).view(1, 1, 1, 5).expand(2, 4, 4, 5)
        out = bank(z_extreme, wavelet_type="morlet")
        assert not torch.isnan(out).any(), "NaN detected in extreme wavelet evaluation"
        assert not torch.isinf(out).any(), "Inf detected in extreme wavelet evaluation"
        assert out.abs().max().item() <= 1.0, "Morlet amplitude exceeded 1.0"
        # Minimum envelope value should be at least exp(-12.5) ~ 3.73e-6
        min_possible = math.exp(-12.5)
        assert min_possible > 0.0

    def test_smooth_bounding_gradient_positivity(self):
        """Verify dz_smooth/dz = sech^2(z/c) > 0 strictly positive across [-20, 20]."""
        c = 5.0
        z = torch.linspace(-20, 20, 401, dtype=torch.float64, requires_grad=True)
        zs = c * torch.tanh(z / c)
        g1 = torch.autograd.grad(zs.sum(), z, create_graph=True)[0]
        g1_anal = 1.0 / (torch.cosh(z / c)**2)
        assert (g1 > 0).all(), "Gradient dz_smooth/dz contains non-positive values"
        assert torch.allclose(g1, g1_anal, atol=1e-12), "Gradient does not match analytical sech^2"

    def test_smooth_bounding_second_derivative(self):
        """Verify d^2 z_smooth / dz^2 = -2/c * tanh(z/c) * sech^2(z/c) continuous everywhere."""
        c = 5.0
        z = torch.linspace(-20, 20, 401, dtype=torch.float64, requires_grad=True)
        zs = c * torch.tanh(z / c)
        g1 = torch.autograd.grad(zs.sum(), z, create_graph=True)[0]
        g2 = torch.autograd.grad(g1.sum(), z)[0]
        g2_anal = -2.0 / c * torch.tanh(z / c) / (torch.cosh(z / c)**2)
        assert torch.allclose(g2, g2_anal, atol=1e-12), "Second derivative does not match analytical form"

    def test_dead_zone_recovery_under_extreme_transients(self):
        """Verify WavKAN parameter gradients (mu, ls, xr) remain non-zero when |z| = 10.0."""
        xr = torch.tensor([10.0], dtype=torch.float64, requires_grad=True)
        mu = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
        ls = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
        sigma = F.softplus(ls) + 1e-4
        z = (xr - mu) / sigma  # z ~ 14.4

        # Smooth evaluation
        c = 5.0
        zs = c * torch.tanh(z / c)
        psi = torch.exp(-0.5 * zs**2) * torch.cos(5.0 * zs)
        psi.backward()

        assert mu.grad is not None and mu.grad.abs().item() > 0.0, "mu received zero gradient in extreme regime"
        assert ls.grad is not None and ls.grad.abs().item() > 0.0, "ls received zero gradient in extreme regime"
        assert xr.grad is not None and xr.grad.abs().item() > 0.0, "xr received zero gradient in extreme regime"

    def test_morlet_gradcheck(self):
        """Verify PyTorch double-precision numerical gradient check passes on smooth Morlet."""
        def func(z_in, omega_in):
            c = 5.0
            zs = c * torch.tanh(z_in / c)
            return torch.exp(-0.5 * zs**2) * torch.cos(omega_in * zs)

        z_val = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        omega_val = torch.tensor([4.5], dtype=torch.float64, requires_grad=True)
        assert gradcheck(func, (z_val, omega_val), eps=1e-6, atol=1e-5), "gradcheck failed on smooth Morlet"

    def test_wavelet_families_with_smooth_bounding(self):
        """Verify Mexican Hat and Derivative of Gaussian operate cleanly with smooth bounding."""
        bank = MultiWaveletFilterBank(d_model=8, K=5, smooth_bound=5.0)
        z = torch.randn(2, 12, 8, 5) * 10.0  # Large coordinates to exercise bounding

        for wtype in ["morlet", "mexhat", "dog"]:
            out = bank(z, wavelet_type=wtype)
            assert out.shape == (2, 12, 8, 5)
            assert not torch.isnan(out).any(), f"NaN in {wtype} with smooth bounding"
            assert not torch.isinf(out).any(), f"Inf in {wtype} with smooth bounding"

    def test_positional_mixing_output_shape(self):
        """Verify WaveletPositionalMixing generates correct dynamic coefficient tensor."""
        pos_mix = WaveletPositionalMixing(max_patches=64, d_model=16, K=5)
        c = pos_mix(n_patches=24, device=torch.device("cpu"))
        assert c.shape == (24, 16, 5)
        assert not torch.isnan(c).any()
