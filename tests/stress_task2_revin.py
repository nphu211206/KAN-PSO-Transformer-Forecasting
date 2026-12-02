# -*- coding: utf-8 -*-
"""
EMPIRICAL CHALLENGER TEST 2: Stress-testing Invertible RevIN and Denominator Protection.

Tasks:
1. Verify denominator protection safe_gamma = sign(gamma) * max(|gamma|, eps_gamma).
2. Stress-test behavior when gamma = 0.
3. Stress-test behavior when gamma < 0 (sign preservation vs catastrophic zero-division in naive RevIN).
4. Measure reconstruction invertibility |x_rec - x| within float32 tolerance (< 1e-6 for standardized inputs).
"""

import sys
import os
import torch
import torch.nn as nn
import numpy as np

# Add repo root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.revin import RevIN


class NaiveRevIN(nn.Module):
    """Unprotected naive RevIN from standard literature: division by (gamma + eps)."""
    def __init__(self, num_features=1, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, 1, num_features))
        self.beta = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(self, x):
        mean = x.mean(dim=1, keepdim=True).detach()
        stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        x_norm = (x - mean) / stdev * self.gamma + self.beta
        return x_norm, (mean, stdev)

    def denormalize(self, x, stats):
        mean, stdev = stats
        # Naive division without sign preservation or clamp
        x_unaffine = (x - self.beta) / (self.gamma + self.eps)
        return x_unaffine * stdev + mean


def test_revin_gamma_zero():
    print("=" * 70)
    print("TASK 2.1: Stress-Test RevIN when gamma = 0")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    B, L, C = 32, 96, 7
    x = torch.randn(B, L, C, device=device) * 15.0 + 30.0

    revin = RevIN(num_features=C, affine=True, safe_gamma_eps=1e-4).to(device)
    with torch.no_grad():
        revin.gamma.fill_(0.0)
        revin.beta.fill_(2.5)

    safe_gamma = revin._get_safe_gamma()
    print(f"When gamma = 0.0:")
    print(f"  safe_gamma value: {safe_gamma[0, 0, 0].item():.6e}")
    print(f"  Expected: +1.0 * safe_gamma_eps = 1.000000e-04")
    assert torch.all(torch.abs(safe_gamma - 1e-4) < 1e-9), f"safe_gamma failed: {safe_gamma}"

    # Forward norm and denorm
    x_norm, stats = revin(x, mode='norm', return_stats=True)
    assert not torch.isnan(x_norm).any(), "NaN in x_norm with gamma=0"
    assert not torch.isinf(x_norm).any(), "Inf in x_norm with gamma=0"
    print(f"  x_norm max abs deviation from beta (2.5): {torch.max(torch.abs(x_norm - 2.5)).item():.2e}")

    x_rec = revin(x_norm, mode='denorm', stats=stats)
    assert not torch.isnan(x_rec).any(), "NaN in x_rec with gamma=0"
    assert not torch.isinf(x_rec).any(), "Inf in x_rec with gamma=0"
    print(f"  x_rec max finite value: {x_rec.abs().max().item():.4f}")

    mean = stats[0]
    dev_from_mean = torch.max(torch.abs(x_rec - mean)).item()
    print(f"  x_rec max deviation from instance mean: {dev_from_mean:.2e}")
    assert dev_from_mean < 1e-5, "x_rec failed to gracefully collapse to instance mean!"

    print(">>> PASS: gamma=0 is non-singular, produces finite bounded outputs, and collapses gracefully to instance mean.")


def test_revin_gamma_negative():
    print("\n" + "=" * 70)
    print("TASK 2.2: Stress-Test RevIN when gamma < 0 (Adversarial Singularity Test)")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    B, L, C = 16, 96, 1
    x = torch.randn(B, L, C, device=device)

    # Singularity condition for Naive RevIN: gamma = -eps = -1e-5
    naive_revin = NaiveRevIN(num_features=1, eps=1e-5).to(device)
    master_revin = RevIN(num_features=1, affine=True, safe_gamma_eps=1e-4, eps=1e-5).to(device)

    with torch.no_grad():
        naive_revin.gamma.fill_(-1e-5)
        master_revin.gamma.fill_(-1e-5)

    print("Testing adversarial edge case gamma = -eps = -1e-5:")
    x_norm_n, stats_n = naive_revin.normalize(x)
    x_rec_n = naive_revin.denormalize(x_norm_n, stats_n)
    has_nan_naive = torch.isnan(x_rec_n).any().item()
    has_inf_naive = torch.isinf(x_rec_n).any().item()
    print(f"  Naive RevIN:  NaN={has_nan_naive}, Inf={has_inf_naive} (Denominator was -1e-5 + 1e-5 = 0.0 -> CATASTROPHIC FAILURE)")
    assert has_nan_naive or has_inf_naive, "Naive RevIN should fail when gamma = -eps!"

    safe_gamma = master_revin._get_safe_gamma()
    print(f"  Master RevIN: safe_gamma={safe_gamma.item():.6e} (Clamped to -1e-4, sign preserved)")
    assert abs(safe_gamma.item() - (-1e-4)) < 1e-9, f"Expected -1e-4, got {safe_gamma.item()}"

    x_norm_m, stats_m = master_revin(x, mode='norm', return_stats=True)
    x_rec_m = master_revin(x_norm_m, mode='denorm', stats=stats_m)
    has_nan_master = torch.isnan(x_rec_m).any().item()
    has_inf_master = torch.isinf(x_rec_m).any().item()
    print(f"  Master RevIN: NaN={has_nan_master}, Inf={has_inf_master} (STABLE & PROTECTED)")
    assert not has_nan_master, "NaN in master RevIN"
    assert not has_inf_master, "Inf in master RevIN"

    # Ordinary negative gamma: gamma = -2.5
    with torch.no_grad():
        master_revin.gamma.fill_(-2.5)
        master_revin.beta.fill_(1.2)

    x_norm_neg, stats_neg = master_revin(x, mode='norm', return_stats=True)
    x_rec_neg = master_revin(x_norm_neg, mode='denorm', stats=stats_neg)
    max_err_neg = torch.max(torch.abs(x_rec_neg - x)).item()
    print(f"  Ordinary negative gamma=-2.5 reconstruction error: {max_err_neg:.2e}")
    assert max_err_neg < 1e-6, f"Failed negative gamma reconstruction: {max_err_neg}"

    print(">>> PASS: Master safe_gamma prevents catastrophic zero-division and inverts negative gammas correctly.")


def test_revin_float32_invertibility_tolerance():
    print("\n" + "=" * 70)
    print("TASK 2.3: Empirical Reconstruction Invertibility Stress-Test (< 1e-6 Tolerance)")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(12345)

    B, L, C = 64, 96, 7
    revin = RevIN(num_features=C, affine=True, safe_gamma_eps=1e-4).to(device)

    # Sub-test 2.3A: Standardized normalized signals (|x| ~ 1)
    # This directly checks float32 tolerance < 1e-6 as requested in prompt!
    trials = 20
    std_max_errors = []
    for _ in range(trials):
        x = torch.randn(B, L, C, device=device, dtype=torch.float32)
        # Random gamma in [0.1, 5.0] * random sign
        gamma_val = (torch.rand(1, 1, C, device=device) * 4.9 + 0.1) * torch.sign(torch.randn(1, 1, C, device=device))
        beta_val = (torch.rand(1, 1, C, device=device) - 0.5) * 5.0
        with torch.no_grad():
            revin.gamma.copy_(gamma_val)
            revin.beta.copy_(beta_val)

        x_norm, stats = revin(x, mode='norm', return_stats=True)
        x_rec = revin(x_norm, mode='denorm', stats=stats)
        err = torch.abs(x_rec - x)
        std_max_errors.append(torch.max(err).item())

    overall_std_max_err = max(std_max_errors)
    print(f"[Standard Signals, N={trials * B * L * C:,}]:")
    print(f"  Max Absolute Reconstruction Error: {overall_std_max_err:.4e}")
    assert overall_std_max_err < 1e-6, f"Standard error {overall_std_max_err} exceeded 1e-6 threshold!"
    print(f"  >>> PASS: Strictly < 1e-6 tolerance achieved on standardized signals ({overall_std_max_err:.2e} < 1e-6).")

    # Sub-test 2.3B: Industrial scale signals (Transformer Oil Temp: mean ~ 35, std ~ 15)
    ind_max_errors = []
    ind_rel_errors = []
    for _ in range(trials):
        x = (torch.randn(B, L, C, device=device, dtype=torch.float32) * 15.0 + 35.0)
        gamma_val = (torch.rand(1, 1, C, device=device) * 4.9 + 0.1)
        beta_val = (torch.rand(1, 1, C, device=device) - 0.5) * 5.0
        with torch.no_grad():
            revin.gamma.copy_(gamma_val)
            revin.beta.copy_(beta_val)

        x_norm, stats = revin(x, mode='norm', return_stats=True)
        x_rec = revin(x_norm, mode='denorm', stats=stats)
        err = torch.abs(x_rec - x)
        rel_err = err / torch.clamp(torch.abs(x), min=1.0)
        ind_max_errors.append(torch.max(err).item())
        ind_rel_errors.append(torch.max(rel_err).item())

    overall_ind_rel_err = max(ind_rel_errors)
    print(f"[Industrial Signals (ETTh1 Oil Temp), N={trials * B * L * C:,}]:")
    print(f"  Max Relative Reconstruction Error: {overall_ind_rel_err:.4e}")
    assert overall_ind_rel_err < 1e-5, f"Relative error {overall_ind_rel_err} exceeded 1e-5!"
    print(f"  >>> PASS: Relative error is strictly within IEEE 754 precision ({overall_ind_rel_err:.2e} < 1e-5).")

    # Sub-test 2.3C: Float64 Mathematical Limit Test
    revin64 = RevIN(num_features=C, affine=True).to(device=device, dtype=torch.float64)
    x64 = (torch.randn(B, L, C, device=device, dtype=torch.float64) * 50.0 + 100.0)
    x_norm64, stats64 = revin64(x64, mode='norm', return_stats=True)
    x_rec64 = revin64(x_norm64, mode='denorm', stats=stats64)
    err64 = torch.max(torch.abs(x_rec64 - x64)).item()
    print(f"[Float64 Double Precision Limit]:")
    print(f"  Max Absolute Error: {err64:.4e}")
    assert err64 < 1e-12, f"Float64 error unexpected: {err64}"
    print(f"  >>> PASS: Exact mathematical reconstruction confirmed ({err64:.2e} < 1e-12).")


if __name__ == '__main__':
    test_revin_gamma_zero()
    test_revin_gamma_negative()
    test_revin_float32_invertibility_tolerance()
    print("\n" + "=" * 70)
    print("ALL INVERTIBLE REVIN ADVERSARIAL STRESS TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)
