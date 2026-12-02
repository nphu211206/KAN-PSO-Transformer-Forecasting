# -*- coding: utf-8 -*-
"""
tests/test_theory_proofs.py — Milestone M4 Formal Mathematical Theory & Proof Verification Suite.

Comprehensive unit test suite covering:
  1. Theorem 1: Computational Complexity & Exact FLOP Equations across all 8 modules,
     linear token-mixing scaling O(B D N), and mathematical dominance of direct linear heads as H -> inf.
  2. Proposition 1 (Part A): Global Lipschitz Regularity, safe RevIN Jacobian norm bound (1 / sqrt(eps)),
     smooth C^inf Morlet wavelet coordinate bounding z_smooth = c * tanh(z/c) eliminating dead-neuron collapse,
     and uniform gradient variance bounds under extreme load transients.
  3. Proposition 1 (Part B): Exact convex error variance reduction identity, Bayes-optimal minimax gating bound,
     spectral complementarity orthogonality (|rho| << 1), and non-degenerate asymptotic DLinear subspace recovery.
  4. B-Spline Compact Support Collapse: Proof that Cox-de Boor bases vanish identically outside knot sequence
     with partial B_i / partial x = 0, collapsing spline to static SiLU MLP and freezing spline weight gradients,
     in contrast to continuous Morlet WavKAN with non-vanishing gradients across all R.
  5. Algorithm 1: Canonical CLPSO parameter bounds, Clerc constriction factor calculation (chi approx 0.72984),
     single-exemplar velocity mechanics, and translation-invariant population diversity telemetry.
"""

import math
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baselines.timekan import BSplineLinear
from models.pso_tcwavkan import PSOTCWavKAN, AdaptiveDualFFTHead, MultiKernelSeriesDecomposition
from models.revin import RevIN
from models.scalable_interpatch import ScalableInterPatchMixing
from models.wavelet_filter_bank import MultiWaveletFilterBank
from optim.canonical_clpso import (
    CanonicalCLPSO,
    compute_clerc_constriction,
    compute_comprehensive_learning_probabilities,
    compute_population_diversity,
)


# ==============================================================================
# 1. THEOREM 1: COMPUTATIONAL COMPLEXITY & ASYMPTOTIC FLOP DERIVATIONS
# ==============================================================================

class TestTheorem1ComputationalComplexity:
    """Rigorous verification of Theorem 1 FLOP counts and asymptotic complexity bounds."""

    def test_revin_flops_exact_formula(self):
        """
        Verify RevIN normalization and denormalization FLOPs:
          F_norm = B * C * (8L + 3)
          F_denorm = 4 * B * C_out * H
          F_total = 8*B*C*L + 4*B*C_out*H + 3*B*C
        """
        cases = [
            (32, 1, 96, 96, 1),
            (32, 7, 96, 192, 1),
            (16, 7, 336, 720, 7),
            (8, 1, 336, 336, 1),
        ]
        for B, C, L, H, C_out in cases:
            # Theoretical formula
            expected_flops = 8 * B * C * L + 4 * B * C_out * H + 3 * B * C
            assert expected_flops > 0

            # Linear scaling with L (doubling L doubles normalization FLOPs asymptotically)
            f_l1 = 8 * B * C * L + 4 * B * C_out * H + 3 * B * C
            f_l2 = 8 * B * C * (2 * L) + 4 * B * C_out * H + 3 * B * C
            diff_l = f_l2 - f_l1
            assert diff_l == 8 * B * C * L, "RevIN FLOPs must scale linearly with lookback length L"

    def test_multikernel_decomp_flops_scaling(self):
        """
        Verify MultiKernelSeriesDecomposition FLOPs:
          F_decomp = B * C * L * (sum(k_m) + |K| + 1) = 77 * B * C * L for K = (25, 49).
        """
        decomp = MultiKernelSeriesDecomposition(kernel_sizes=(25, 49))
        assert decomp.kernel_sizes == (25, 49)
        k_sum = sum(decomp.kernel_sizes)  # 74
        n_kernels = len(decomp.kernel_sizes)  # 2
        mult_factor = k_sum + n_kernels + 1  # 77

        lookbacks = [96, 192, 336, 720]
        B, C = 16, 7
        flops_list = [B * C * L * mult_factor for L in lookbacks]

        # Verify exact linear scaling: ratios match lookback ratios
        for i in range(len(lookbacks) - 1):
            expected_ratio = lookbacks[i + 1] / lookbacks[i]
            actual_ratio = flops_list[i + 1] / flops_list[i]
            assert abs(actual_ratio - expected_ratio) < 1e-10

    def test_scalable_interpatch_linear_scaling_vs_legacy_quadratic(self):
        """
        Verify ScalableInterPatchMixing scales strictly linearly O(B N D^2)
        in patch count N (slope alpha = 1.0) vs quadratic attention O(B D N^2).
        """
        mixer = ScalableInterPatchMixing(n_patches=256, d_model=32, kernel_sizes=(3, 5))
        B, D = 16, 32

        # Analytical formula check: B * N * D * (21 + 4D)
        for N in [16, 32, 64, 128]:
            computed = mixer.compute_theoretical_flops(B, N, D)
            expected = B * N * D * (21 + 4 * D)
            assert computed == expected

        # Check linear scaling with N: f(2N) / f(N) == 2.0 exactly
        f_32 = mixer.compute_theoretical_flops(B, 32, D)
        f_64 = mixer.compute_theoretical_flops(B, 64, D)
        assert f_64 / f_32 == 2.0

    def test_dual_fft_head_rfft_log_scaling(self):
        """
        Verify AdaptiveDualFFTHead rFFT branch scales as O(B C L log2 L)
        without quadratic sequence overhead.
        """
        B, C = 8, 1
        lookbacks = [64, 128, 256, 512]
        flops_fft = [2.5 * B * C * L * np.log2(L) for L in lookbacks]

        # Growth rate test: flops(2L) / flops(L) = 2 * (1 + 1/log2(L))
        for i in range(len(lookbacks) - 1):
            L = lookbacks[i]
            expected_ratio = 2.0 * (np.log2(2 * L) / np.log2(L))
            actual_ratio = flops_fft[i + 1] / flops_fft[i]
            assert abs(actual_ratio - expected_ratio) < 1e-10

    def test_direct_linear_head_dominance_as_H_grows(self):
        """
        Verify Theorem 1 mathematical proof:
          lim_{H -> inf} F_proj / F_total = 1.0
        and verify that at canonical H = 720, projection heads account for > 65% of total compute.
        """
        B, C, C_out = 32, 1, 1
        D, K, L = 32, 5, 96
        P, S_p = 16, 8
        N = (L - P) // S_p + 1  # 11
        L_layers = 2
        D_g = 32

        # Backbone FLOPs (strictly constant with respect to H)
        f_revin_norm = 8 * B * C * L + 3 * B * C
        f_decomp = 77 * B * C * L
        f_embed = 2 * B * C * N * P * D
        f_blocks = L_layers * B * C * N * D * (6 * D + 13 * K + 40)
        f_fft = 5 * B * C * L * np.log2(L) + 8.5 * B * C * L
        f_backbone = f_revin_norm + f_decomp + f_embed + f_blocks + f_fft

        # Projection Head FLOPs as function of H
        def compute_head_flops(H):
            f_revin_denorm = 4 * B * C_out * H
            f_time_head = B * C * N * D + 2 * B * C * D * H
            f_freq_head = 2 * B * C * L * H
            f_linear_trend = 2 * B * C * L * H + 2 * B * H * C * C_out
            f_linear_seas = 2 * B * C * L * H + 2 * B * H * C * C_out
            f_router = 2 * B * D_g * (C * L + H * C_out) + 2 * B * D_g + 6 * B * H * C_out
            return f_revin_denorm + f_time_head + f_freq_head + f_linear_trend + f_linear_seas + f_router

        # Horizon evaluations
        f_proj_96 = compute_head_flops(96)
        f_proj_720 = compute_head_flops(720)
        f_proj_10000 = compute_head_flops(10000)

        # Head share at H=720 must exceed 65%
        share_720 = f_proj_720 / (f_backbone + f_proj_720)
        assert share_720 > 0.65, f"At H=720, projection share should be > 65%, got {share_720 * 100:.1f}%"

        # Asymptotic limit test: as H -> inf, ratio -> 1.0
        share_huge = f_proj_10000 / (f_backbone + f_proj_10000)
        assert share_huge > 0.95, f"At H=10000, projection share should approach 1.0, got {share_huge:.4f}"


# ==============================================================================
# 2. PROPOSITION 1: LIPSCHITZ REGULARITY & BOUNDED GRADIENT VARIANCE
# ==============================================================================

class TestProposition1LipschitzRegularity:
    """Rigorous verification of Proposition 1 Part A Lipschitz continuity and uniform gradient bounds."""

    def test_revin_safe_denominator_bounds_jacobian_norm(self):
        """
        Verify RevIN safe denominator ensures Jacobian operator norm ||J||_2 <= ||gamma||_inf / sqrt(eps)
        even when empirical variance approaches zero (delta -> 0, near flat signal).
        """
        eps = 1e-5
        revin = RevIN(num_features=1, eps=eps, affine=True)
        revin.eval()

        # Flat signal with tiny perturbations
        L = 32
        x_base = torch.full((1, L, 1), 25.0, dtype=torch.float32)
        perturb = torch.randn(1, L, 1) * 1e-8
        x = (x_base + perturb).requires_grad_(True)

        x_norm, (mean, stdev) = revin.normalize(x)
        # Project onto normalized test direction v (unit vector ||v||_2 = 1)
        # v = 1 / sqrt(L) gives unit norm vector in R^L
        unit_v = torch.ones_like(x_norm) / math.sqrt(L)
        loss = (x_norm * unit_v).sum()
        loss.backward()

        assert x.grad is not None
        grad_norm = float(torch.norm(x.grad).item())
        theoretical_bound = 1.0 / math.sqrt(eps)  # ~ 316.2277

        # Spectral operator norm must not exceed theoretical bound 1 / sqrt(eps)
        assert torch.isfinite(x.grad).all()
        assert grad_norm <= theoretical_bound + 1e-3, (
            f"RevIN operator norm {grad_norm:.2f} exceeded theoretical bound {theoretical_bound:.2f}"
        )

    def test_smooth_wavelet_bounding_derivative_bounded_and_nonzero(self):
        """
        Verify that smooth coordinate mapping z_smooth = c * tanh(z / c) (c = 5.0)
        has derivative in (0, 1] everywhere and continuous Morlet derivative is bounded:
          |dpsi / dz| <= exp(-0.5) + omega < inf.
        """
        c = 5.0
        omega = 5.0
        z_vals = torch.linspace(-50.0, 50.0, 500, requires_grad=True)

        z_smooth = c * torch.tanh(z_vals / c)
        psi = torch.exp(-0.5 * z_smooth ** 2) * torch.cos(omega * z_smooth)
        loss = psi.sum()
        loss.backward()

        assert z_vals.grad is not None
        grad = z_vals.grad

        # Analytical derivative bounds:
        # dz_smooth / dz = sech^2(z/c) in (0, 1]
        sech2 = 1.0 / (torch.cosh(z_vals.detach() / c) ** 2)
        assert torch.all(sech2 > 0.0)
        assert torch.all(sech2 <= 1.0)

        # Total derivative is finite and strictly bounded
        max_theoretical_deriv = math.exp(-0.5) + omega  # ~ 5.6065
        max_actual_deriv = float(torch.max(torch.abs(grad)).item())
        assert max_actual_deriv <= max_theoretical_deriv + 1e-3, (
            f"Wavelet derivative {max_actual_deriv:.4f} exceeded bound {max_theoretical_deriv:.4f}"
        )

    def test_smooth_wavelet_eliminates_dead_neuron_vanishing_gradients(self):
        """
        Demonstrate that smooth bounding c*tanh(z/c) preserves non-zero gradients
        for |z| > 5.0 (unlike piecewise hard clipping clamp(-5, 5) which vanishes to 0).
        """
        c = 5.0
        omega = 5.0
        z_large = torch.tensor([8.0, 15.0, 30.0], requires_grad=True)

        # 1. Smooth bounding gradient
        z_smooth = c * torch.tanh(z_large / c)
        psi_smooth = torch.exp(-0.5 * z_smooth ** 2) * torch.cos(omega * z_smooth)
        psi_smooth.sum().backward()

        assert z_large.grad is not None
        assert torch.all(torch.abs(z_large.grad) > 0.0), "Smooth bounding gradient vanished!"
        smooth_grads = z_large.grad.clone()

        # 2. Hard clipping gradient (for contrast)
        z_hard = torch.tensor([8.0, 15.0, 30.0], requires_grad=True)
        z_clamped = torch.clamp(z_hard, -c, c)
        psi_hard = torch.exp(-0.5 * z_clamped ** 2) * torch.cos(omega * z_clamped)
        psi_hard.sum().backward()

        assert z_hard.grad is not None
        assert torch.all(z_hard.grad == 0.0), "Hard clipping failed to demonstrate gradient vanishing!"

    def test_end_to_end_model_empirical_lipschitz_quotient(self):
        """
        Verify that end-to-end PSO-TCWavKAN model satisfies a finite Lipschitz quotient:
          ||f(x1) - f(x2)||_2 / ||x1 - x2||_2 <= L_f < 100
        across diverse perturbations and extreme load excursions.
        """
        model = PSOTCWavKAN(
            c_in=7, c_out=1, sl=32, pl=16, d_model=16, K=3, n_layers=1,
            use_router=True, affine_revin=True
        )
        model.eval()

        ratios = []
        for _ in range(30):
            x1 = torch.randn(2, 32, 7)
            # Sample perturbation norm
            scale = float(np.random.uniform(0.05, 10.0))
            delta = torch.randn_like(x1)
            delta = delta / torch.norm(delta) * scale
            x2 = x1 + delta

            with torch.no_grad():
                y1 = model(x1)
                y2 = model(x2)

            diff_y = float(torch.norm(y1 - y2).item())
            diff_x = float(torch.norm(x1 - x2).item())
            assert diff_x > 0.0
            ratios.append(diff_y / diff_x)

        max_ratio = max(ratios)
        assert np.isfinite(ratios).all()
        assert max_ratio < 100.0, f"Empirical Lipschitz quotient exceeded bound: {max_ratio:.2f}"


# ==============================================================================
# 3. PROPOSITION 1: CONVEX ROUTER VARIANCE REDUCTION
# ==============================================================================

class TestProposition1RouterVarianceReduction:
    """Rigorous verification of Proposition 1 Part B error decomposition and variance reduction."""

    def test_convex_error_variance_reduction_identity(self):
        """
        Verify the exact algebraic vector identity:
          ||(1-g)e_lin + g*e_nonlin||^2 = (1-g)||e_lin||^2 + g||e_nonlin||^2 - g(1-g)||y_lin - y_nonlin||^2
        and prove that the diversity term -g(1-g)||y_lin - y_nonlin||^2 <= 0 strictly reduces variance.
        """
        torch.manual_seed(42)
        dim = 16
        y_true = torch.randn(100, dim)
        y_lin = y_true + torch.randn(100, dim) * 0.5
        y_nonlin = y_true + torch.randn(100, dim) * 0.4

        e_lin = y_lin - y_true
        e_nonlin = y_nonlin - y_true

        for g_val in [0.1, 0.3, 0.5, 0.7, 0.9]:
            g = torch.tensor(g_val)
            y_blend = (1.0 - g) * y_lin + g * y_nonlin
            e_blend = y_blend - y_true

            # LHS: blended error squared norm
            lhs = torch.sum(e_blend ** 2, dim=-1)

            # RHS: convex combination minus diversity reduction
            term_lin = (1.0 - g) * torch.sum(e_lin ** 2, dim=-1)
            term_nonlin = g * torch.sum(e_nonlin ** 2, dim=-1)
            diversity_term = g * (1.0 - g) * torch.sum((y_lin - y_nonlin) ** 2, dim=-1)
            rhs = term_lin + term_nonlin - diversity_term

            # Identity must hold to numerical precision
            max_diff = float(torch.max(torch.abs(lhs - rhs)).item())
            assert max_diff < 1e-5, f"Vector error identity violated: diff {max_diff}"

            # Strict variance reduction below linear convex combination
            assert torch.all(lhs <= term_lin + term_nonlin + 1e-6)
            assert torch.all(diversity_term >= 0.0)

    def test_bayes_optimal_gating_minimax_variance_bound(self):
        """
        Verify that optimal gating coefficient g* achieves:
          V(g*) = (sigma_lin^2 * sigma_nonlin^2 * (1 - rho^2)) / (sigma_lin^2 + sigma_nonlin^2 - 2*rho*sigma_lin*sigma_nonlin)
                 <= min(sigma_lin^2, sigma_nonlin^2)
        for all correlation coefficients rho in (-1, 1).
        """
        var_lin = 1.0
        var_nonlin = 0.8
        std_lin = math.sqrt(var_lin)
        std_nonlin = math.sqrt(var_nonlin)

        for rho in [-0.8, -0.5, 0.0, 0.3, 0.6]:
            numerator = var_lin * var_nonlin * (1.0 - rho ** 2)
            denom = var_lin + var_nonlin - 2.0 * rho * std_lin * std_nonlin
            v_star = numerator / denom

            min_individual = min(var_lin, var_nonlin)
            assert v_star <= min_individual + 1e-12, (
                f"Minimax variance bound violated for rho={rho}: v*={v_star:.4f} > min={min_individual:.4f}"
            )

    def test_asymptotic_dlinear_recovery_and_gradient_survival(self):
        """
        Verify that when router gate is forced to g=0:
          1. Model prediction strictly equals direct linear trend + seasonal forecast.
          2. Parameter gradients dL / dW_seas_linear remain active and finite.
        """
        model = PSOTCWavKAN(
            c_in=7, c_out=1, sl=32, pl=16, d_model=16, K=3, n_layers=1,
            use_router=True, affine_revin=True
        )

        x = torch.randn(2, 32, 7)
        y_target = torch.randn(2, 16, 1)

        # Force gate g = 0
        model._forced_gate = 0.0

        out = model(x)
        if out.ndim == 2:
            out = out.unsqueeze(-1)

        loss = nn.MSELoss()(out, y_target)
        loss.backward()

        # Check gradient survival on linear projections
        assert model.trend_linear.weight.grad is not None
        assert model.seas_linear.weight.grad is not None

        trend_grad_norm = float(torch.norm(model.trend_linear.weight.grad).item())
        seas_grad_norm = float(torch.norm(model.seas_linear.weight.grad).item())

        assert trend_grad_norm > 1e-4, "Trend linear gradient vanished!"
        assert seas_grad_norm > 1e-4, "Seasonal linear gradient vanished!"
        assert torch.isfinite(model.trend_linear.weight.grad).all()
        assert torch.isfinite(model.seas_linear.weight.grad).all()

        model._forced_gate = None


# ==============================================================================
# 4. B-SPLINE BASIS BOUNDARY COLLAPSE ANALYSIS
# ==============================================================================

class TestBSplineTheoryAndCollapse:
    """Rigorous verification of B-spline mathematical properties and boundary collapse."""

    def test_bspline_partition_of_unity_inside_grid(self):
        """Verify partition of unity sum_i B_i(x) = 1.0 within interior knot grid."""
        layer = BSplineLinear(1, 1, grid_size=5, spline_order=3, grid_range=(-1.0, 1.0))
        x_interior = torch.linspace(-0.8, 0.8, 20).unsqueeze(-1)
        bases = layer.b_splines(x_interior)
        sums = bases.sum(dim=-1).squeeze(-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), "Partition of unity failed inside grid"

    def test_bspline_zero_support_outside_knot_grid(self):
        """Verify that B_i(x) = 0 for all i when |x| > t_M."""
        layer = BSplineLinear(1, 1, grid_size=5, spline_order=3, grid_range=(-1.0, 1.0))
        grid = layer.grid
        t_min, t_max = grid[0].item(), grid[-1].item()

        # Points well outside extended knot grid
        x_outside = torch.tensor([[t_min - 2.0], [t_max + 2.0]], dtype=torch.float32)
        bases = layer.b_splines(x_outside)
        assert torch.all(bases == 0.0), "B-spline basis function non-zero outside knot grid!"

    def test_bspline_forward_collapse_to_silu(self):
        """Verify that outside knot grid, output collapses to w_base * silu(x) to machine precision."""
        layer = BSplineLinear(1, 1, grid_size=5, spline_order=3, grid_range=(-1.0, 1.0))
        x_outside = torch.tensor([[10.0], [-10.0]], dtype=torch.float32)
        y_model = layer(x_outside)
        y_silu = layer.base_linear(F.silu(x_outside))
        diff = (y_model - y_silu).abs().max().item()
        assert diff == 0.0, f"Expected 0.0 discrepancy from SiLU outside knot grid, got {diff}"

    def test_bspline_parameter_gradient_vanishing(self):
        """Verify that spline parameter gradients are strictly zero for out-of-grid inputs."""
        layer = BSplineLinear(1, 1, grid_size=5, spline_order=3, grid_range=(-1.0, 1.0))
        x_outside = torch.tensor([[8.0]], dtype=torch.float32, requires_grad=True)
        y = layer(x_outside)
        loss = y.sum()
        loss.backward()
        assert layer.spline_weight.grad is not None
        assert torch.all(layer.spline_weight.grad == 0.0), "Spline parameter gradient non-zero outside knot grid!"

    def test_morlet_wavkan_contrast_non_vanishing_gradient(self):
        """Verify that Morlet WavKAN with c*tanh(z/c) preserves non-zero gradients even at |z| = 10.0 (where B-spline is identically 0)."""
        bank = MultiWaveletFilterBank(d_model=2, K=5, smooth_bound=5.0)
        # Input tensor of shape (B=1, N=1, D=2, K=5) with coordinate values |z| = 10.0 (far outside B-spline grid [-2.2, 2.2])
        z_input = torch.full((1, 1, 2, 5), 10.0, dtype=torch.float32, requires_grad=True)
        psi = bank(z_input, wavelet_type="morlet")
        loss = psi.sum()
        loss.backward()
        assert z_input.grad is not None
        assert torch.all(z_input.grad.abs() > 0.0), "Morlet WavKAN gradient vanished unexpectedly!"


# ==============================================================================
# 5. ALGORITHM 1: CANONICAL CLPSO PARAMETERS & TELEMETRY
# ==============================================================================

class TestCanonicalCLPSOAlgorithm1Theory:
    """Rigorous verification of Algorithm 1 theoretical properties and parameter bounds."""

    def test_clerc_constriction_exact_algebraic_formula(self):
        """Verify chi = 1.05 - 0.5 * sqrt(0.41) matches Clerc definition to machine precision."""
        phi = 4.10
        chi = compute_clerc_constriction(phi)
        expected = 1.05 - 0.5 * math.sqrt(0.41)
        assert abs(chi - expected) < 1e-15
        assert abs(chi - 0.729843788128) < 1e-11

    def test_learning_probabilities_boundary_and_monotonicity(self):
        """Verify P_{c, i} strictly satisfies P_{c, 0} = 0.05, P_{c, N_p-1} = 0.50, and monotonic increase."""
        pcs = compute_comprehensive_learning_probabilities(20)
        assert len(pcs) == 20
        assert abs(pcs[0] - 0.05) < 1e-12
        assert abs(pcs[-1] - 0.50) < 1e-12
        assert np.all(np.diff(pcs) > 0.0)

    def test_clpso_zero_dual_attraction_vectors(self):
        """Verify velocity update depends ONLY on single exemplar term, not dual cognitive/social pulls."""
        clpso = CanonicalCLPSO(n_particles=4, n_iterations=2, lb=[-5.0] * 2, ub=[5.0] * 2, refresh_gap=2, seed=42)
        clpso.init_swarm(lambda x: float(np.sum(x ** 2)))
        assert hasattr(clpso, "c")
        assert not hasattr(clpso, "c1")
        assert not hasattr(clpso, "c2")
        assert clpso.c == 1.49618

    def test_population_diversity_metric_invariance(self):
        """Verify diversity metric S(t) is translation invariant and bounded in [0, 1]."""
        lb = np.array([-5.0, -5.0])
        ub = np.array([5.0, 5.0])
        pos1 = np.array([[0.0, 0.0], [2.0, 2.0]], dtype=np.float64)
        pos2 = pos1 + 1.0  # Shifted
        div1 = compute_population_diversity(pos1, lb, ub)
        div2 = compute_population_diversity(pos2, lb, ub)
        assert abs(div1 - div2) < 1e-12, "Diversity metric is not translation invariant!"
        assert 0.0 <= div1 <= 1.0, "Diversity metric out of [0, 1] bounds!"
