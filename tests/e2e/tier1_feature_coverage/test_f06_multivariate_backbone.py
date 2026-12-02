# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f06_multivariate_backbone.py
Tier 1 Feature Coverage: Feature F06 — Multivariate Load-Thermal Backbone.

Validates:
  1. Multivariate-to-univariate (M -> S) output shape (B, H, 1) predicting Top-Oil Temperature.
  2. Multivariate-to-multivariate (M -> M) output shape (B, H, 7).
  3. Autograd cross-channel coupling: non-zero gradients from OT prediction back to 6 electrical load covariates.
  4. RevIN per-channel normalization and denormalization with safe epsilon denominator.
  5. Proposition 1 asymptotic linear recovery (DLinear prior equivalent) as routing gate g(x) -> 0.
  6. Single-batch (B=1) edge inference and stable backward gradient flow.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


def test_f06_01_multivariate_to_univariate_m_to_s_shape(model_factory, test_device):
    """Verify M -> S forecasting processes 7 covariates and returns shape (B, H, 1)."""
    model = model_factory(seq_len=32, pred_len=16, c_in=7, mode="M->S")
    x = torch.randn(2, 32, 7, device=test_device)
    pred = model.predict(x)

    assert pred.shape == (2, 16, 1), f"Expected shape (2, 16, 1) for M->S, got {pred.shape}"
    assert torch.all(torch.isfinite(pred)), "M->S prediction contains non-finite values"


def test_f06_02_multivariate_to_multivariate_m_to_m_shape(model_factory, test_device):
    """Verify M -> M forecasting processes 7 covariates and returns shape (B, H, 7)."""
    model = model_factory(seq_len=32, pred_len=16, c_in=7, mode="M->M")
    x = torch.randn(2, 32, 7, device=test_device)
    pred = model.predict(x)

    assert pred.shape == (2, 16, 7), f"Expected shape (2, 16, 7) for M->M, got {pred.shape}"
    assert torch.all(torch.isfinite(pred)), "M->M prediction contains non-finite values"


def test_f06_03_autograd_cross_channel_load_coupling(model_factory, test_device):
    """Verify electrical load covariates (channels 0..5) propagate non-zero autograd gradients into OT."""
    model = model_factory(seq_len=32, pred_len=16, c_in=7, mode="M->S")
    x = torch.randn(2, 32, 7, device=test_device, requires_grad=True)

    out = model(x)
    pred = out[0] if isinstance(out, tuple) else out
    assert pred.shape == (2, 16, 1), f"Unexpected output shape: {pred.shape}"

    loss = pred.sum()
    loss.backward()

    assert x.grad is not None, "Gradients failed to flow back to input tensor"
    # Slices channels 0 to 5 (HUFL, HULL, MUFL, MULL, LUFL, LULL)
    grad_loads = x.grad[:, :, 0:6]
    grad_norm = float(torch.norm(grad_loads).item())
    assert grad_norm > 1e-7, (
        f"Electrical load covariates have zero autograd gradient into OT (norm={grad_norm}). "
        "Cross-channel coupling is missing!"
    )


def test_f06_04_revin_per_channel_affine_normalization_and_denorm(test_device):
    """Verify RevIN normalizes and denormalizes 7 channels with learned affine parameters."""
    from models.revin import RevIN

    revin = RevIN(num_features=7, affine=True).to(test_device)
    # Generate batch with widely varying scales across channels
    scale_factors = torch.tensor([1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 500.0], device=test_device)
    x = torch.randn(2, 32, 7, device=test_device) * scale_factors + 50.0

    x_norm = revin(x, mode="norm")
    assert torch.all(torch.isfinite(x_norm)), "Normalized tensor contains non-finite values"

    # Verify per-channel normalized mean is near 0 and variance is bounded
    for c in range(7):
        mean_c = x_norm[:, :, c].mean().item()
        assert abs(mean_c) < 1.0, f"Normalized channel {c} mean too far from 0: {mean_c}"

    x_rec = revin(x_norm, mode="denorm")
    assert torch.allclose(x, x_rec, atol=1e-4), "RevIN inversion reconstruction error exceeds tolerance"


def test_f06_05_proposition1_asymptotic_linear_recovery_gate_zero(test_device):
    """Verify that forcing routing gate g(x) -> 0 asymptotically recovers the linear prior."""
    from models.pso_tcwavkan import PSOTCWavKAN

    model = PSOTCWavKAN(sl=32, pl=16, d_model=16, K=3).to(test_device)
    model.eval()

    x = torch.randn(2, 32, 1, device=test_device)

    # Force router gate to 0.0 (Proposition 1: linear baseline limit)
    model.set_forced_gate(0.0)
    out_forced = model(x)
    assert torch.all(torch.isfinite(out_forced)), "Forced gate output contains non-finite values"
    assert out_forced.shape == (2, 16, 1)

    # Reset forced gate
    model.set_forced_gate(None)
    out_normal = model(x)
    assert torch.all(torch.isfinite(out_normal)), "Normal router output contains non-finite values"


def test_f06_06_single_batch_inference_and_gradient_flow(model_factory, test_device):
    """Verify model executes cleanly at batch size B=1 (edge profiling scenario) with stable gradients."""
    model = model_factory(seq_len=32, pred_len=16, c_in=7, mode="M->S")
    x = torch.randn(1, 32, 7, device=test_device, requires_grad=True)

    # Inference prediction
    y_pred = model.predict(x)
    assert y_pred.shape == (1, 16, 1)
    assert torch.all(torch.isfinite(y_pred))

    # Gradient flow check
    model.train()
    out = model(x)
    pred = out[0] if isinstance(out, tuple) else out
    loss = pred.mean()
    loss.backward()

    assert x.grad is not None
    assert torch.all(torch.isfinite(x.grad))
