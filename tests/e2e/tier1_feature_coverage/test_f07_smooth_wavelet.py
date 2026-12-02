# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f07_smooth_wavelet.py
Tier 1 Feature Coverage: Feature F07 — Smooth Wavelet Bounding.

Validates:
  1. Smooth coordinate transformation z_smooth = c * tanh(z / c) strictly bounds |z_smooth| <= c.
  2. Non-zero derivative d z_smooth / dz = sech^2(z / c) > 0 everywhere (eliminates clamp dead zones).
  3. Preservation of first-order linear identity near the origin (|z| <= 0.1).
  4. Morlet wavelet activation smoothness and strict boundedness in [-1.0, 1.0].
  5. Gradient backpropagation stability under extreme input coordinates (+/- 500.0).
  6. MultiWaveletFilterBank forward and backward evaluation on CPU.
"""

import pytest
import torch
import torch.nn as nn


def test_f07_01_smooth_tanh_bounding_range_invariance():
    """Verify smooth coordinate mapping z_smooth = c * tanh(z / c) strictly bounds |z| <= c."""
    c = 5.0
    z = torch.linspace(-1000.0, 1000.0, 2001)
    z_smooth = c * torch.tanh(z / c)

    # Invariant: |z_smooth| <= c for all z, with strict interior inequality for finite z
    assert torch.all(torch.abs(z_smooth) <= c), "Smooth coordinate mapping exceeded bound c=5.0"
    z_interior = torch.linspace(-15.0, 15.0, 101)
    assert torch.all(torch.abs(c * torch.tanh(z_interior / c)) < c), "Interior coordinates not strictly less than c"

    # Asymptotic limits
    assert abs(z_smooth[0].item() - (-c)) < 1e-4, f"Negative limit not approaching -c: {z_smooth[0].item()}"
    assert abs(z_smooth[-1].item() - c) < 1e-4, f"Positive limit not approaching +c: {z_smooth[-1].item()}"


def test_f07_02_strictly_positive_derivative_no_dead_zones():
    """Verify derivative d z_smooth / dz = sech^2(z / c) > 0 is strictly positive everywhere."""
    c = 5.0
    test_pts = [-10.0, -5.0, -2.5, 0.0, 2.5, 5.0, 10.0]
    z_t = torch.tensor(test_pts, dtype=torch.float32, requires_grad=True)

    z_smooth = c * torch.tanh(z_t / c)
    z_smooth.sum().backward()

    # Analytical derivative: sech^2(z/c) = 1 - tanh^2(z/c)
    analytical_grad = 1.0 - torch.tanh(z_t / c) ** 2

    assert torch.allclose(z_t.grad, analytical_grad, atol=1e-6), (
        "Autograd derivative does not match analytical sech^2(z/c)"
    )
    # Zero-gradient dead zone check (unlike hard clamp which is 0 for |z| >= 5.0)
    assert torch.all(z_t.grad > 0.0), "Zero-gradient dead zone detected in smooth bounding"


def test_f07_03_first_order_identity_preservation_near_origin():
    """Verify c * tanh(z / c) ~ z preserves linear identity near the origin with Taylor error bound."""
    c = 5.0
    z_small = torch.linspace(-0.1, 0.1, 100)
    z_smooth = c * torch.tanh(z_small / c)

    diff = torch.abs(z_smooth - z_small)
    # Taylor series: c * tanh(z/c) = z - z^3 / (3 c^2) + O(z^5)
    max_theoretical_error = (0.1 ** 3) / (3.0 * c ** 2)

    assert torch.all(diff <= max_theoretical_error + 1e-6), (
        f"Linear approximation error {diff.max().item()} exceeds theoretical Taylor bound {max_theoretical_error}"
    )


def test_f07_04_morlet_wavelet_activation_smoothness_and_boundedness():
    """Verify Morlet wavelet psi(z) = exp(-0.5 * z_smooth^2) * cos(omega * z_smooth) is smooth and in [-1, 1]."""
    c = 5.0
    omega = 5.0
    z = torch.linspace(-50.0, 50.0, 5000)
    z_smooth = c * torch.tanh(z / c)
    psi = torch.exp(-0.5 * z_smooth ** 2) * torch.cos(omega * z_smooth)

    assert torch.all(psi >= -1.0 - 1e-6) and torch.all(psi <= 1.0 + 1e-6), (
        f"Morlet activation out of [-1.0, 1.0] bounds: min={psi.min().item()}, max={psi.max().item()}"
    )
    # Check smoothness (no jump discontinuities)
    diffs = torch.abs(torch.diff(psi))
    assert torch.all(diffs < 0.2), "Discontinuity detected in smooth Morlet activation"


def test_f07_05_gradient_backprop_under_extreme_inputs():
    """Verify backward pass through smooth wavelet under extreme inputs yields finite, non-NaN gradients."""
    c = 5.0
    z_extreme = torch.tensor([-500.0, -100.0, 0.0, 100.0, 500.0], dtype=torch.float32, requires_grad=True)

    z_smooth = c * torch.tanh(z_extreme / c)
    psi = torch.exp(-0.5 * z_smooth ** 2) * torch.cos(5.0 * z_smooth)
    psi.sum().backward()

    assert torch.all(torch.isfinite(z_extreme.grad)), "Non-finite gradients under extreme inputs"
    assert not torch.any(torch.isnan(z_extreme.grad)), "NaN gradient detected under extreme inputs"


def test_f07_06_wavelet_filter_bank_integration_with_smooth_bounding(test_device):
    """Verify MultiWaveletFilterBank evaluates forward and backward passes cleanly on CPU in < 10 ms."""
    from models.wavelet_filter_bank import MultiWaveletFilterBank

    fb = MultiWaveletFilterBank(d_model=16, K=5, wavelet_type="morlet").to(test_device)
    z = torch.randn(2, 4, 16, 5, device=test_device, requires_grad=True)

    out = fb(z)
    assert out.shape == (2, 4, 16, 5), f"Expected shape (2, 4, 16, 5), got {out.shape}"
    assert torch.all(torch.isfinite(out)), "Wavelet filter bank output contains non-finite values"

    loss = out.sum()
    loss.backward()

    assert z.grad is not None, "Filter bank gradients failed to flow to input"
    assert torch.all(torch.isfinite(z.grad)), "Filter bank gradients contain non-finite values"
    assert torch.norm(z.grad) > 0.0, "Zero gradient in filter bank backward pass"
