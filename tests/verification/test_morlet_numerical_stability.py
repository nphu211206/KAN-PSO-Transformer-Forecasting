# -*- coding: utf-8 -*-
"""
tests/verification/test_morlet_numerical_stability.py
Rigorous stress-testing of Continuous Morlet Wavelet numerical stability:
1. Evaluation of psi(t) = pi^(-1/4) * exp(-t^2/2) * cos(omega0 * t) across t in [-10, 10]
   and extreme out-of-distribution values (up to +/-100).
2. Verification of zero NaN, zero Inf, and smooth bounded gradients.
3. Comparison of PyTorch autograd gradients vs exact closed-form analytic derivatives.
4. Positive softplus dilations (sigma = softplus(sigma_tilde) + 1e-4 > 0).
5. Chain rule edge gradient stability with respect to translation (mu) and scale (sigma).
"""

import math
from typing import Dict, Any
import numpy as np
import torch
import torch.nn.functional as F


def test_morlet_wavelet_properties() -> Dict[str, Any]:
    print("=" * 80)
    print("STEP 1: CONTINUOUS MORLET MOTHER WAVELET STABILITY ON [-10, 10]")
    print("=" * 80)

    omega0 = 5.336
    constant_factor = math.pi ** -0.25  # ~ 0.7511255444649425

    # 1. Dense evaluation grid across [-10, 10]
    t = torch.linspace(-10.0, 10.0, steps=200000, requires_grad=True, dtype=torch.float64)

    # Compute psi(t)
    psi = constant_factor * torch.exp(-0.5 * t**2) * torch.cos(omega0 * t)

    # Assert zero NaN, zero Inf
    nan_count = torch.isnan(psi).sum().item()
    inf_count = torch.isinf(psi).sum().item()
    print(f"Total points evaluated on [-10, 10]: {t.numel():,}")
    print(f"NaN count: {nan_count}")
    print(f"Inf count: {inf_count}")
    assert nan_count == 0, f"Found {nan_count} NaNs in psi(t)!"
    assert inf_count == 0, f"Found {inf_count} Infs in psi(t)!"

    # Amplitude bounds
    max_val = torch.max(psi).item()
    min_val = torch.min(psi).item()
    abs_max = torch.max(torch.abs(psi)).item()
    print(f"Max value:     {max_val:+.8f}")
    print(f"Min value:     {min_val:+.8f}")
    print(f"Peak |psi(t)|: {abs_max:.8f} (Theoretical upper bound pi^(-1/4): {constant_factor:.8f})")
    assert abs_max <= constant_factor + 1e-12, "Wavelet amplitude exceeded theoretical envelope pi^(-1/4)!"

    # Boundary values at t = +/- 10
    psi_at_neg10 = (constant_factor * torch.exp(torch.tensor(-50.0)) * torch.cos(torch.tensor(-53.36))).item()
    psi_at_pos10 = (constant_factor * torch.exp(torch.tensor(-50.0)) * torch.cos(torch.tensor(53.36))).item()
    print(f"Boundary value at t = -10.0: {psi_at_neg10:.4e}")
    print(f"Boundary value at t = +10.0: {psi_at_pos10:.4e}")
    assert not math.isnan(psi_at_neg10) and not math.isinf(psi_at_neg10)
    assert not math.isnan(psi_at_pos10) and not math.isinf(psi_at_pos10)

    # Extreme out-of-distribution values: t in [-100, 100]
    t_extreme = torch.tensor([-100.0, -50.0, -20.0, 20.0, 50.0, 100.0], dtype=torch.float64)
    psi_extreme = constant_factor * torch.exp(-0.5 * t_extreme**2) * torch.cos(omega0 * t_extreme)
    assert not torch.isnan(psi_extreme).any(), "NaN found in extreme evaluations!"
    assert not torch.isinf(psi_extreme).any(), "Inf found in extreme evaluations!"
    assert torch.all(torch.abs(psi_extreme) < 1e-15), "Extreme values must decay exponentially to < 1e-15!"
    print("[PASS] Extreme values t in [-100, 100] are zero NaN/Inf and smoothly bounded (< 1e-15).")

    # 2. Gradient verification: Autograd vs Closed-form Analytic Derivative
    # Analytic formula: dpsi/dt = -pi^(-1/4) * exp(-t^2/2) * [ t * cos(omega0*t) + omega0 * sin(omega0*t) ]
    analytic_grad = -constant_factor * torch.exp(-0.5 * t**2) * (t * torch.cos(omega0 * t) + omega0 * torch.sin(omega0 * t))

    # Backward pass for autograd
    grad_output = torch.ones_like(psi)
    psi.backward(gradient=grad_output)
    autograd_grad = t.grad

    # Max absolute gradient error
    grad_diff = torch.abs(autograd_grad - analytic_grad)
    max_grad_diff = torch.max(grad_diff).item()
    print(f"\nGradient Verification (Autograd vs Closed-Form Analytic Derivative):")
    print(f"  Max absolute difference: {max_grad_diff:.4e}")
    assert max_grad_diff < 1e-10, f"Autograd does not match analytic derivative (diff={max_grad_diff})!"
    print("  [PASS] Autograd matches closed-form analytic derivative to machine precision (< 1e-10).")

    # Gradient boundedness
    max_grad = torch.max(torch.abs(autograd_grad)).item()
    print(f"  Peak |dpsi/dt| across all t in [-10, 10]: {max_grad:.6f}")
    assert max_grad < 10.0, f"Gradient explosion detected: peak gradient is {max_grad}!"
    print(f"  [PASS] Gradients are smoothly bounded: sup |dpsi/dt| = {max_grad:.4f} < 10.0.")

    # 3. Softplus dilation positivity verification
    print("\n" + "=" * 80)
    print("STEP 2: SOFTPLUS DILATION POSITIVITY & BOUNDEDNESS VERIFICATION")
    print("=" * 80)
    eps_sigma = 1e-4
    sigma_tilde = torch.linspace(-100.0, 100.0, steps=100000, requires_grad=True, dtype=torch.float64)
    sigma = F.softplus(sigma_tilde) + eps_sigma

    min_sigma = torch.min(sigma).item()
    max_sigma = torch.max(sigma).item()
    print(f"Sweep sigma_tilde in [-100, 100]:")
    print(f"  Minimum dilation sigma: {min_sigma:.6e} (Target >= {eps_sigma})")
    print(f"  Maximum dilation sigma: {max_sigma:.4f}")
    assert min_sigma >= eps_sigma, f"Dilation collapsed below epsilon: {min_sigma} < {eps_sigma}!"
    print("  [PASS] Dilation sigma is strictly positive across the entire domain (inf sigma >= 1e-4).")

    # Dilation gradient
    sigma.backward(torch.ones_like(sigma))
    grad_sigma_tilde = sigma_tilde.grad
    min_grad = torch.min(grad_sigma_tilde).item()
    max_grad = torch.max(grad_sigma_tilde).item()
    print(f"  Dilation derivative range d(sigma)/d(sigma_tilde) = sigmoid(sigma_tilde): [{min_grad:.4e}, {max_grad:.4f}]")
    assert min_grad >= 0.0 and max_grad <= 1.0, "Dilation derivative outside [0, 1]!"
    print("  [PASS] Dilation derivative strictly bounded within [0, 1].")

    # 4. WavKAN Edge Chain Rule Gradients under Random & Adversarial Inputs
    print("\n" + "=" * 80)
    print("STEP 3: FULL WAVKAN EDGE PARAMETER GRADIENT STABILITY")
    print("=" * 80)
    torch.manual_seed(42)

    # Edge parameters
    K = 6
    w_base = torch.randn(1, requires_grad=True, dtype=torch.float64)
    w_wave = torch.randn(K, requires_grad=True, dtype=torch.float64)
    mu = torch.randn(K, requires_grad=True, dtype=torch.float64)
    log_sigma = torch.randn(K, requires_grad=True, dtype=torch.float64)

    # Adversarial input sweep: normal values, out-of-grid excursions, and near zero
    x_test = torch.tensor([-50.0, -10.0, -2.5, -0.001, 0.0, 0.001, 2.5, 10.0, 50.0], requires_grad=True, dtype=torch.float64)

    # Forward pass through edge
    sig = F.softplus(log_sigma) + eps_sigma
    z = (x_test.unsqueeze(-1) - mu.unsqueeze(0)) / sig.unsqueeze(0)
    z_clamped = torch.clamp(z, -10.0, 10.0)
    psi_val = constant_factor * torch.exp(-0.5 * z_clamped**2) * torch.cos(omega0 * z_clamped)
    phi = w_base * F.silu(x_test) + torch.sum(w_wave.unsqueeze(0) * psi_val, dim=-1)

    loss = torch.sum(phi ** 2)
    loss.backward()

    # Verify all gradients are finite
    for name, param in [("x_test", x_test), ("w_base", w_base), ("w_wave", w_wave), ("mu", mu), ("log_sigma", log_sigma)]:
        assert param.grad is not None, f"Gradient for {name} is None!"
        assert not torch.isnan(param.grad).any(), f"NaN detected in {name}.grad!"
        assert not torch.isinf(param.grad).any(), f"Inf detected in {name}.grad!"
        print(f"  Parameter {name:>10}: grad norm = {torch.norm(param.grad).item():.6f} (Finite & Stable)")

    print("\n" + "=" * 80)
    print(">> TASK 3 VERIFICATION PASSED: Continuous Morlet Wavelet Stability Confirmed.")
    print("=" * 80)

    # Telemetry summary
    return {
        "max_wavelet_val": max_val,
        "min_wavelet_val": min_val,
        "max_grad_diff": max_grad_diff,
        "peak_gradient": max_grad,
        "min_dilation": min_sigma,
    }


if __name__ == "__main__":
    test_morlet_wavelet_properties()
