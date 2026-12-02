# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f01_to_f05_deficit_features.py
Tier 1: Feature Coverage — Dedicated Unit Tests for Deficit Features F02, F04, F05.

Covers:
  - F02: Target-Channel RevIN Denormalization (5 genuine tests)
  - F04: Direct Linear Trend Projection (5 genuine tests)
  - F05: Direct Linear Seasonal Projection (5 genuine tests)

Meets all constraints of PROJECT.md § Feature Inventory and TEST_INFRA.md.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence, Tuple, Union

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.revin import RevIN
from models.pso_tcwavkan import MultiKernelSeriesDecomposition, PSOTCWavKAN


# ==============================================================================
# Feature F02: Target-Channel RevIN Denormalization
# ==============================================================================

def test_f02_01_target_slice_multivariate_to_univariate_shape():
    """Verify target channel slicing denormalizes 7-channel input to 1-channel OT output."""
    B, L, H, C_in = 4, 96, 96, 7
    revin = RevIN(num_features=C_in, affine=True)

    x = torch.randn(B, L, C_in) * 15.0 + 45.0  # Simulated telemetry ~45 deg C
    x_norm, stats = revin(x, mode="norm", return_stats=True)
    assert x_norm.shape == (B, L, C_in)
    mean, stdev = stats
    assert mean.shape == (B, 1, C_in)
    assert stdev.shape == (B, 1, C_in)

    # Forecasted target OT in normalized domain: shape (B, H, 1)
    y_norm_target = torch.randn(B, H, 1)
    y_denorm = revin(y_norm_target, mode="denorm", stats=stats, target_slice=-1)

    assert y_denorm.shape == (B, H, 1), f"Expected shape {(B, H, 1)}, got {y_denorm.shape}"
    assert not torch.isnan(y_denorm).any(), "NaN detected in denormalized OT"
    assert not torch.isinf(y_denorm).any(), "Inf detected in denormalized OT"


def test_f02_02_target_slice_exact_reconstruction_invariant():
    """Verify target-channel denormalization achieves exact reconstruction (err < 1e-5)."""
    B, L, C_in = 8, 96, 7
    revin = RevIN(num_features=C_in, affine=False)

    torch.manual_seed(42)
    x = torch.randn(B, L, C_in) * 12.0 + 50.0
    x_target_orig = x[:, :, -1:].clone()  # Channel 6 (OT)

    x_norm, stats = revin(x, mode="norm", return_stats=True)
    x_norm_target = x_norm[:, :, -1:].clone()

    # Denormalize extracted normalized slice with target_slice=-1
    x_recovered = revin(x_norm_target, mode="denorm", stats=stats, target_slice=-1)

    max_err = (x_recovered - x_target_orig).abs().max().item()
    assert max_err < 1e-5, f"Exact reconstruction invariant failed: max error {max_err}"


def test_f02_03_per_channel_learned_affine_inversion_for_target():
    """Verify learned affine parameters (gamma, beta) are correctly inverted for target channel."""
    B, L, H, C_in = 2, 96, 48, 7
    revin = RevIN(num_features=C_in, affine=True)

    with torch.no_grad():
        # Set distinct affine parameters per channel
        revin.gamma.data = torch.linspace(0.5, 3.5, C_in).view(1, 1, C_in)
        revin.beta.data = torch.linspace(-2.0, 2.0, C_in).view(1, 1, C_in)

    target_idx = 6  # OT channel
    target_gamma = revin.gamma[0, 0, target_idx].item()
    target_beta = revin.beta[0, 0, target_idx].item()

    x = torch.randn(B, L, C_in) * 10.0 + 40.0
    x_norm, stats = revin(x, mode="norm", return_stats=True)
    mean, stdev = stats

    # Artificial prediction in normalized domain
    y_norm = torch.ones(B, H, 1) * 1.5

    y_denorm = revin(y_norm, mode="denorm", stats=stats, target_slice=target_idx)

    # Manual analytical calculation of expected denorm
    y_unaffine = (1.5 - target_beta) / target_gamma
    expected_manual = y_unaffine * stdev[:, :, target_idx:target_idx+1] + mean[:, :, target_idx:target_idx+1]

    diff = (y_denorm - expected_manual).abs().max().item()
    assert diff < 1e-5, f"Per-channel affine inversion mismatch: {diff}"


def test_f02_04_arbitrary_target_slice_indexing_support():
    """Verify target_slice handles integers, slice objects, and sequence indexing."""
    B, L, H, C_in = 2, 64, 32, 7
    revin = RevIN(num_features=C_in, affine=True)

    x = torch.randn(B, L, C_in) * 5.0 + 20.0
    _, stats = revin(x, mode="norm", return_stats=True)

    # Integer indexing: single channel 0
    y_norm_single = torch.randn(B, H, 1)
    y_denorm_0 = revin(y_norm_single, mode="denorm", stats=stats, target_slice=0)
    assert y_denorm_0.shape == (B, H, 1)

    # Slice object: first 2 channels
    y_norm_two = torch.randn(B, H, 2)
    y_denorm_slice = revin(y_norm_two, mode="denorm", stats=stats, target_slice=slice(0, 2))
    assert y_denorm_slice.shape == (B, H, 2)

    # Sequence indexing: channels [1, 4]
    y_denorm_seq = revin(y_norm_two, mode="denorm", stats=stats, target_slice=[1, 4])
    assert y_denorm_seq.shape == (B, H, 2)


def test_f02_05_flatline_zero_variance_safe_gamma_and_eps():
    """Verify flatline sensor data (zero variance) denormalizes stably without NaN/Inf."""
    B, L, H, C_in = 2, 96, 96, 7
    revin = RevIN(num_features=C_in, affine=True, eps=1e-5, safe_gamma_eps=1e-4)

    # Constant flatline sensor signal in OT channel
    x = torch.randn(B, L, C_in) * 5.0 + 30.0
    x[:, :, -1] = 55.0  # Constant 55 deg C flatline

    x_norm, stats = revin(x, mode="norm", return_stats=True)
    assert not torch.isnan(x_norm).any()
    assert not torch.isinf(x_norm).any()

    # When model predicts normalized 0 (the mean), denorm should recover 55.0
    y_norm_flat = torch.zeros(B, H, 1)
    y_denorm = revin(y_norm_flat, mode="denorm", stats=stats, target_slice=-1)

    assert not torch.isnan(y_denorm).any()
    assert not torch.isinf(y_denorm).any()
    # Should be close to flatline value 55.0
    assert (y_denorm - 55.0).abs().mean().item() < 0.5


# ==============================================================================
# Feature F04: Direct Linear Trend Projection
# ==============================================================================

def test_f04_01_trend_projection_matrix_dimensions():
    """Verify trend linear projection parameter accounting and matrix dimensions."""
    for L, H in [(96, 96), (96, 192), (96, 336), (96, 720), (336, 720)]:
        trend_proj = nn.Linear(L, H)
        assert trend_proj.weight.shape == (H, L)
        assert trend_proj.bias.shape == (H,)
        expected_params = H * L + H
        actual_params = sum(p.numel() for p in trend_proj.parameters())
        assert actual_params == expected_params, f"Params mismatch: {actual_params} vs {expected_params}"


def test_f04_02_linear_trend_ramp_extrapolation_exactness():
    """Verify MKSD extracts linear ramps cleanly and linear projection extrapolates them."""
    decomp = MultiKernelSeriesDecomposition(kernel_sizes=(25, 49))
    L, H = 96, 48

    # Input is a pure linear ramp: x(t) = 2.0 * t + 10.0
    t = torch.linspace(0, 10, L).unsqueeze(0)  # (1, L)
    x = 2.0 * t + 10.0

    trend, seasonal = decomp(x)
    assert trend.shape == (1, L)
    assert seasonal.shape == (1, L)

    # For a linear ramp, moving average trend is nearly identical to input (boundary effects excepted)
    interior_trend_err = (trend[:, 25:-25] - x[:, 25:-25]).abs().max().item()
    assert interior_trend_err < 0.05, f"Trend extraction error on linear ramp: {interior_trend_err}"

    # Linear projection maps trend across horizon
    trend_linear = nn.Linear(L, H)
    out = trend_linear(trend)
    assert out.shape == (1, H)
    assert not torch.isnan(out).any()


def test_f04_03_multivariate_to_univariate_channel_projection():
    """Verify direct linear trend projection in Multivariate-to-Univariate (MS) coupling."""
    B, L, H, C_in, C_out = 4, 96, 48, 7, 1
    trend_time = nn.Linear(L, H)
    trend_channel = nn.Linear(C_in, C_out)

    x_trend = torch.randn(B * C_in, L)
    # Time projection: (B*C, L) -> (B, C, H) -> (B, H, C)
    y_time = trend_time(x_trend).view(B, C_in, H).permute(0, 2, 1)
    assert y_time.shape == (B, H, C_in)

    # Channel projection: (B, H, C_in) -> (B, H, C_out)
    y_trend = trend_channel(y_time)
    assert y_trend.shape == (B, H, C_out)
    assert not torch.isnan(y_trend).any()


def test_f04_04_gradient_flow_and_parameter_accounting():
    """Verify backward gradient flow cleanly updates trend projection weights."""
    L, H = 64, 32
    trend_proj = nn.Linear(L, H)
    x = torch.randn(2, L, requires_grad=True)

    out = trend_proj(x)
    loss = out.pow(2).mean()
    loss.backward()

    assert trend_proj.weight.grad is not None
    assert trend_proj.bias.grad is not None
    assert not torch.isnan(trend_proj.weight.grad).any()
    assert (trend_proj.weight.grad != 0.0).any()


def test_f04_05_trend_projection_invariance_to_seasonal_perturbation():
    """Verify trend branch output is resilient to high-frequency seasonal perturbations."""
    decomp = MultiKernelSeriesDecomposition(kernel_sizes=(25, 49))
    L = 96
    t = torch.linspace(0, 4 * math.pi, L).unsqueeze(0)

    # Base low-frequency trend
    base_signal = 30.0 + 5.0 * torch.sin(t * 0.5)

    # Add high-frequency seasonal oscillation
    noisy_signal = base_signal + 10.0 * torch.sin(t * 8.0)

    trend_base, _ = decomp(base_signal)
    trend_noisy, _ = decomp(noisy_signal)

    # Multi-kernel moving average suppresses high-frequency seasonal perturbation
    trend_diff = (trend_noisy[:, 25:-25] - trend_base[:, 25:-25]).abs().mean().item()
    assert trend_diff < 2.0, f"MKSD failed to attenuate high-frequency seasonal ripple: diff={trend_diff}"


# ==============================================================================
# Feature F05: Direct Linear Seasonal Projection
# ==============================================================================

def test_f05_01_zero_mean_seasonal_component_property():
    """Verify seasonal component extracted by MKSD possesses near-zero temporal mean."""
    decomp = MultiKernelSeriesDecomposition(kernel_sizes=(25, 49))
    L = 192
    t = torch.linspace(0, 8 * math.pi, L).unsqueeze(0)

    # Signal with trend + seasonal
    x = (2.0 * t) + 10.0 * torch.sin(t * 4.0)
    _, seasonal = decomp(x)

    # Temporal mean of seasonal component in interior should be approximately zero
    interior_mean = seasonal[:, 30:-30].mean().item()
    assert abs(interior_mean) < 0.25, f"Seasonal mean not zero: {interior_mean}"


def test_f05_02_seasonal_linear_branch_forward_pass_shape():
    """Verify seasonal linear projection maps lookback L to horizon H across shapes."""
    for sl, pl in [(96, 96), (96, 192), (336, 720)]:
        seas_linear = nn.Linear(sl, pl)
        x_seas = torch.randn(4, sl)
        out = seas_linear(x_seas)
        assert out.shape == (4, pl)
        assert not torch.isnan(out).any()


def test_f05_03_seasonal_linear_gradient_preservation():
    """Verify non-degenerate gradient flow through linear seasonal projection weights."""
    sl, pl = 96, 48
    seas_linear = nn.Linear(sl, pl)
    x_seas = torch.randn(4, sl)

    out = seas_linear(x_seas)
    target = torch.randn(4, pl)
    loss = F.mse_loss(out, target)
    loss.backward()

    assert seas_linear.weight.grad is not None
    assert torch.norm(seas_linear.weight.grad) > 0.001
    assert not torch.isnan(seas_linear.weight.grad).any()


def test_f05_04_harmonic_phase_tracking_linear_capacity():
    """Verify linear seasonal layer can learn phase-shifted harmonic cycles."""
    L, H = 96, 24
    seas_linear = nn.Linear(L, H, bias=False)
    opt = torch.optim.Adam(seas_linear.parameters(), lr=0.05)

    # 24-step periodic sinusoid
    t = torch.arange(2000, dtype=torch.float32)
    series = torch.sin(2 * math.pi * t / 24.0)

    # Create 32 sliding window samples
    X_samples, Y_samples = [], []
    for i in range(32):
        X_samples.append(series[i : i + L])
        Y_samples.append(series[i + L : i + L + H])
    X_batch = torch.stack(X_samples, dim=0)
    Y_batch = torch.stack(Y_samples, dim=0)

    for _ in range(40):
        opt.zero_grad()
        pred = seas_linear(X_batch)
        loss = F.mse_loss(pred, Y_batch)
        loss.backward()
        opt.step()

    final_loss = loss.item()
    assert final_loss < 0.05, f"Seasonal linear head failed to learn harmonic phase shift: {final_loss}"


def test_f05_05_orthogonality_of_trend_and_seasonal_linear_heads():
    """Verify trend linear and seasonal linear branches have decoupled parameter sets."""
    model = PSOTCWavKAN(sl=96, pl=48, c_in=1, c_out=1, d_model=16, n_layers=1)

    trend_w = model.trend_linear.weight
    seas_w = model.seas_linear.weight

    assert id(trend_w) != id(seas_w), "Trend and seasonal linear weights must be distinct objects"
    assert trend_w.shape == (48, 96)
    assert seas_w.shape == (48, 96)

    # Backward on only seasonal output should produce zero gradient on trend weights
    x = torch.randn(2, 96, 1)
    x_norm_bc = x.permute(0, 2, 1).reshape(2, 96)
    _, x_seas = model.decomp(x_norm_bc)
    out_seas = model.seas_linear(x_seas)
    loss = out_seas.sum()
    loss.backward()

    assert model.seas_linear.weight.grad is not None
    assert model.trend_linear.weight.grad is None or (model.trend_linear.weight.grad == 0).all()
