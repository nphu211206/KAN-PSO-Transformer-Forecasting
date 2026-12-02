# -*- coding: utf-8 -*-
"""
==============================================================================
Empirical Adversarial Verification Suite: Proposition 1 & Boundary Invariance
==============================================================================
Milestone 1 Challenger 2 Harness (m1_kan_challenger_2)

This suite rigorously stress-tests the Master Architecture implementation:
  1. Continuous routing transition as g(x) -> 0 (DLinear limit) and g(x) -> 1
     (pure TCWavKAN limit), including convex linearity and monotonic convergence.
  2. Adversarial RevIN test on pathological time series:
     - Zero-variance constant flatlines (x = 0, x = 1, x = -100, x = 10^8, x = 10^-8)
     - Uniform stochastic noise U(0, 1) and U(-1, 1)
     - Extreme scales: 10^9 (overflow hazard) and 10^-9 (underflow hazard)
     - Heterogeneous multi-channel pathological batch (C=7)
  3. Zero-crossing affine parameters (gamma = 0, gamma = -1e-5) verifying safe
     denominator protection in RevIN against legacy zero-division singularities.
"""

import os
import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn

from models.revin import RevIN
from models.tcwavkan_master import Decomp_TCWavKAN_Master, InstanceAdaptiveRouter


class TestProposition1ContinuousRouting(unittest.TestCase):
    """
    Challenge 1: Verify continuous routing transition as g(x) -> 0 and g(x) -> 1.
    """

    def setUp(self):
        torch.manual_seed(42)
        self.sl = 96
        self.pl = 96
        self.model = Decomp_TCWavKAN_Master(
            sl=self.sl, pl=self.pl, d_model=32, n_layers=2, K=5
        )
        self.model.eval()
        self.x = torch.randn(4, self.sl, 1)

    def test_dlinear_asymptotic_recovery_at_zero(self):
        """
        Verify that as g -> 0, the prediction analytically and numerically
        collapses to pure DLinear baseline.
        """
        self.model.set_forced_gate(0.0)
        with torch.no_grad():
            y_master_g0 = self.model(self.x)

            # Reference DLinear calculation with identical decomposition & RevIN
            x_norm, stats = self.model.revin(self.x, mode="norm", return_stats=True)
            x_trend, x_seas = self.model.decomp(x_norm.squeeze(-1))
            y_dlinear_norm = self.model.trend_linear(x_trend) + self.model.seas_linear(x_seas)
            y_dlinear = self.model.revin(y_dlinear_norm.unsqueeze(-1), mode="denorm", stats=stats)

            diff = (y_master_g0 - y_dlinear).abs().max().item()

        self.assertLess(
            diff, 1e-6,
            f"Proposition 1 violation: y(g=0) differs from DLinear by {diff:.2e}"
        )
        self.assertEqual(
            diff, 0.0,
            f"Bit-level exactness expected in float32 for g=0, got {diff:.2e}"
        )

    def test_proposition1_long_horizon_l336_h720(self):
        """
        Verify Proposition 1 holds exactly on long lookback and long horizon (L=336, H=720).
        """
        sl, pl = 336, 720
        model = Decomp_TCWavKAN_Master(sl=sl, pl=pl, d_model=32, n_layers=2)
        model.eval()
        x = torch.randn(2, sl, 1)

        model.set_forced_gate(0.0)
        with torch.no_grad():
            y_master_g0 = model(x)

            x_norm, stats = model.revin(x, mode="norm", return_stats=True)
            x_trend, x_seas = model.decomp(x_norm.squeeze(-1))
            y_dlinear_norm = model.trend_linear(x_trend) + model.seas_linear(x_seas)
            y_dlinear = model.revin(y_dlinear_norm.unsqueeze(-1), mode="denorm", stats=stats)

            diff = (y_master_g0 - y_dlinear).abs().max().item()

        self.assertLess(diff, 1e-6)
        self.assertEqual(diff, 0.0)

    def test_proposition1_multichannel_c7(self):
        """
        Verify Proposition 1 holds exactly across multi-channel inputs (C=7).
        """
        sl, pl, C = 96, 96, 7
        model = Decomp_TCWavKAN_Master(sl=sl, pl=pl, d_model=32, n_layers=2, num_features=C)
        model.eval()
        x = torch.randn(2, sl, C)

        model.set_forced_gate(0.0)
        with torch.no_grad():
            y_master_g0 = model(x)

            x_norm, stats = model.revin(x, mode="norm", return_stats=True)
            B, L, C_in = x.shape
            x_norm_1d = x_norm.permute(0, 2, 1).reshape(B * C_in, L)
            x_trend, x_seas = model.decomp(x_norm_1d)
            y_dlinear_norm = model.trend_linear(x_trend) + model.seas_linear(x_seas)
            y_dlinear_3d = y_dlinear_norm.view(B, C_in, pl).permute(0, 2, 1)
            y_dlinear = model.revin(y_dlinear_3d, mode="denorm", stats=stats)

            diff = (y_master_g0 - y_dlinear).abs().max().item()

        self.assertLess(diff, 1e-6)
        self.assertEqual(diff, 0.0)

    def test_kan_recovery_at_one(self):
        """
        Verify that at g -> 1, the seasonal prediction collapses to pure TCWavKAN.
        """
        self.model.set_forced_gate(1.0)
        with torch.no_grad():
            y_master_g1 = self.model(self.x)

            # Manual KAN seasonal path computation
            x_norm, stats = self.model.revin(self.x, mode="norm", return_stats=True)
            x_norm_1d = x_norm.squeeze(-1)
            x_trend, x_seas = self.model.decomp(x_norm_1d)
            y_trend_lin = self.model.trend_linear(x_trend)

            patches = x_seas.unfold(-1, self.model.patch_size, self.model.stride)
            z = self.model.patch_embed(patches)
            for blk in self.model.blocks:
                z = blk(z)
            y_seas_kan = self.model.head(z, x_seas)

            y_kan_norm = y_trend_lin + y_seas_kan
            y_kan_ref = self.model.revin(y_kan_norm.unsqueeze(-1), mode="denorm", stats=stats)

            diff = (y_master_g1 - y_kan_ref).abs().max().item()

        self.assertLess(
            diff, 1e-6,
            f"Boundary invariance violation: y(g=1) differs from pure KAN by {diff:.2e}"
        )

    def test_continuous_convex_transition_and_monotonicity(self):
        """
        Test that for any intermediate g in [0, 1], y(g) is an exact convex
        combination y(g) = (1 - g) * y(0) + g * y(1), and distance to boundaries
        is strictly monotonic.
        """
        with torch.no_grad():
            self.model.set_forced_gate(0.0)
            y_0 = self.model(self.x)
            self.model.set_forced_gate(1.0)
            y_1 = self.model(self.x)

            gates = [
                0.0, 1e-6, 1e-4, 1e-3, 0.01, 0.05, 0.1, 0.25, 0.5,
                0.75, 0.9, 0.95, 0.99, 1.0 - 1e-4, 1.0 - 1e-6, 1.0
            ]

            prev_d0 = -1.0
            prev_d1 = 1e9

            for g in gates:
                self.model.set_forced_gate(g)
                y_g = self.model(self.x)

                # 1. Exact convex linearity check
                y_expected = (1.0 - g) * y_0 + g * y_1
                convex_err = (y_g - y_expected).abs().max().item()
                self.assertLess(
                    convex_err, 1e-6,
                    f"Nonlinear routing distortion at g={g}: error={convex_err:.2e}"
                )

                # 2. Distance metrics
                d0 = (y_g - y_0).abs().max().item()
                d1 = (y_g - y_1).abs().max().item()

                # Distance to y_0 must be non-decreasing with g
                self.assertGreaterEqual(
                    d0 + 1e-7, prev_d0,
                    f"Non-monotonic distance to DLinear at g={g}: {d0} < {prev_d0}"
                )
                # Distance to y_1 must be non-increasing with g
                self.assertLessEqual(
                    d1, prev_d1 + 1e-7,
                    f"Non-monotonic distance to KAN at g={g}: {d1} > {prev_d1}"
                )

                prev_d0 = d0
                prev_d1 = d1

    def test_differentiability_with_respect_to_routing_gate(self):
        """
        Verify that gradients flow smoothly through the convex routing gate
        across intermediate values without gradient explosion or vanishing.
        """
        for g_val in [0.01, 0.1, 0.5, 0.9, 0.99]:
            self.model.train()
            self.model.zero_grad()
            self.model.set_forced_gate(g_val)

            x = self.x.clone().detach().requires_grad_(True)
            y = self.model(x)
            loss = (y ** 2).mean()
            loss.backward()

            self.assertTrue(torch.isfinite(x.grad).all().item())
            self.assertGreater(x.grad.abs().sum().item(), 0.0)

    def test_endogenous_router_boundary_invariance(self):
        """
        Verify that the unconstrained InstanceAdaptiveRouter outputs values
        strictly bounded inside [0, 1] without NaNs/Infs, and that standard
        inputs stay strictly within the interior (0, 1).
        """
        router = InstanceAdaptiveRouter(sl=self.sl, pl=self.pl)
        router.eval()

        # 1. Standard inputs must be strictly within interior (0, 1)
        x_std = torch.randn(4, self.sl)
        with torch.no_grad():
            g_std = router(x_std)
        self.assertTrue(torch.isfinite(g_std).all().item(), "Router produced NaN/Inf on standard input")
        self.assertGreater(g_std.min().item(), 0.0, "Standard input g underflowed to 0.0")
        self.assertLess(g_std.max().item(), 1.0, "Standard input g overflowed to 1.0")

        # 2. Extreme inputs must saturate safely at boundaries [0, 1] without NaNs or Infs
        extreme_inputs = [
            torch.zeros(4, self.sl),
            torch.full((4, self.sl), 1e6),
            torch.full((4, self.sl), -1e6),
            torch.randn(4, self.sl) * 50.0,
        ]

        for x_in in extreme_inputs:
            with torch.no_grad():
                g = router(x_in)
            self.assertTrue(torch.isfinite(g).all().item(), "Router produced NaN/Inf on extreme input")
            self.assertTrue((g >= 0.0).all().item(), f"Router g negative: min={g.min().item()}")
            self.assertTrue((g <= 1.0).all().item(), f"Router g exceeded 1.0: max={g.max().item()}")


class TestAdversarialRevINPathological(unittest.TestCase):
    """
    Challenge 2: Adversarial RevIN tests with pathological time series.
    """

    def setUp(self):
        torch.manual_seed(42)
        self.revin32 = RevIN(num_features=1, affine=True)
        self.revin64 = RevIN(num_features=1, affine=True).to(torch.float64)

    def test_zero_variance_flatline_signals(self):
        """
        Test zero-variance inputs: flatlines where var(x) == 0.
        RevIN must use eps to avoid 0/0 and reconstruct constant signals exactly.
        """
        constants = [0.0, 1.0, -1.0, -123.456, 1e8, 1e-8]
        for c in constants:
            x32 = torch.full((4, 96, 1), c, dtype=torch.float32)
            x_norm, stats = self.revin32(x32, mode="norm", return_stats=True)

            self.assertFalse(torch.isnan(x_norm).any().item(), f"NaN in norm for constant {c}")
            self.assertFalse(torch.isinf(x_norm).any().item(), f"Inf in norm for constant {c}")

            x_rec = self.revin32(x_norm, mode="denorm", stats=stats)
            abs_err = (x32 - x_rec).abs().max().item()

            if abs(c) <= 1e2:
                self.assertLessEqual(
                    abs_err, 1e-6,
                    f"Flatline c={c} reconstruction error {abs_err:.2e} exceeds 1e-6"
                )
            else:
                rel_err = abs_err / abs(c)
                self.assertLessEqual(
                    rel_err, 1e-6,
                    f"Flatline c={c} relative reconstruction error {rel_err:.2e} exceeds 1e-6"
                )

    def test_uniform_stochastic_noise(self):
        """
        Test uniform white noise: U(0, 1) and U(-1, 1).
        Verifies unit variance scaling and exact invertibility.
        """
        test_noises = [
            torch.rand(4, 96, 1, dtype=torch.float32),
            torch.rand(4, 96, 1, dtype=torch.float32) * 2.0 - 1.0,
            torch.rand(4, 96, 1, dtype=torch.float32) * 1000.0 - 500.0,
        ]

        for x in test_noises:
            x_norm, stats = self.revin32(x, mode="norm", return_stats=True)
            self.assertFalse(torch.isnan(x_norm).any().item())
            self.assertFalse(torch.isinf(x_norm).any().item())

            x_rec = self.revin32(x_norm, mode="denorm", stats=stats)
            abs_err = (x - x_rec).abs().max().item()
            denom = max(x.abs().max().item(), 1.0)
            rel_err = abs_err / denom

            self.assertLess(
                rel_err, 1e-6,
                f"Uniform noise relative reconstruction error {rel_err:.2e} exceeds 1e-6"
            )

    def test_extreme_scale_boundaries(self):
        """
        Test extreme scale signals: 10^9 and 10^-9.
        Examines floating-point precision, overflow, underflow, and ULP limits.
        """
        # Test 10^9 in float32 and float64
        x_high_32 = torch.randn(4, 96, 1, dtype=torch.float32) * 1e9 + 1e9
        x_norm32, stats32 = self.revin32(x_high_32, mode="norm", return_stats=True)
        self.assertFalse(torch.isnan(x_norm32).any().item())
        self.assertFalse(torch.isinf(x_norm32).any().item())

        x_rec32 = self.revin32(x_norm32, mode="denorm", stats=stats32)
        # Tensor infinity-norm relative error: ||x - x_rec||_inf / ||x||_inf
        rel_err32 = (x_high_32 - x_rec32).abs().max().item() / x_high_32.abs().max().item()

        # In float32, machine epsilon is 5.96e-8. Relative error must be bounded by machine eps (~1-2 ULPs).
        self.assertLess(
            rel_err32, 1e-6,
            f"Extreme high scale 10^9 relative error {rel_err32:.2e} in float32 exceeds 1e-6"
        )

        # In float64, verify double precision reconstruction error < 1e-14
        x_high_64 = torch.randn(4, 96, 1, dtype=torch.float64) * 1e9 + 1e9
        x_norm64, stats64 = self.revin64(x_high_64, mode="norm", return_stats=True)
        x_rec64 = self.revin64(x_norm64, mode="denorm", stats=stats64)
        rel_err64 = (x_high_64 - x_rec64).abs().max().item() / x_high_64.abs().max().item()
        self.assertLess(
            rel_err64, 1e-14,
            f"Extreme high scale 10^9 relative error {rel_err64:.2e} in float64 exceeds 1e-14"
        )

        # Test 10^-9 in float32 and float64
        x_low_32 = torch.randn(4, 96, 1, dtype=torch.float32) * 1e-9 + 1e-9
        x_norm_low32, stats_low32 = self.revin32(x_low_32, mode="norm", return_stats=True)
        self.assertFalse(torch.isnan(x_norm_low32).any().item())
        self.assertFalse(torch.isinf(x_norm_low32).any().item())

        x_rec_low32 = self.revin32(x_norm_low32, mode="denorm", stats=stats_low32)
        abs_err_low32 = (x_low_32 - x_rec_low32).abs().max().item()
        rel_err_low32 = abs_err_low32 / x_low_32.abs().clamp(min=1e-12).max().item()

        self.assertLess(
            abs_err_low32, 1e-12,
            f"Extreme low scale 10^-9 absolute error {abs_err_low32:.2e} exceeds 1e-12"
        )
        self.assertLess(
            rel_err_low32, 1e-6,
            f"Extreme low scale 10^-9 relative error {rel_err_low32:.2e} exceeds 1e-6"
        )

    def test_heterogeneous_multichannel_pathological_batch(self):
        """
        Test a multi-channel batch where each channel has a distinct pathology:
        Ch 0: Zero flatline
        Ch 1: Large flatline 1e8
        Ch 2: Tiny flatline 1e-8
        Ch 3: Uniform noise U(0, 1)
        Ch 4: High scale noise 1e9
        Ch 5: Low scale noise 1e-9
        Ch 6: Standard normal
        """
        B, L, C = 4, 96, 7
        x_multi = torch.zeros(B, L, C, dtype=torch.float32)
        x_multi[:, :, 0] = 0.0
        x_multi[:, :, 1] = 1e8
        x_multi[:, :, 2] = 1e-8
        x_multi[:, :, 3] = torch.rand(B, L)
        x_multi[:, :, 4] = torch.randn(B, L) * 1e9 + 1e9
        x_multi[:, :, 5] = torch.randn(B, L) * 1e-9 + 1e-9
        x_multi[:, :, 6] = torch.randn(B, L)

        revin_multi = RevIN(num_features=C, affine=True)
        x_norm, stats = revin_multi(x_multi, mode="norm", return_stats=True)

        self.assertFalse(torch.isnan(x_norm).any().item())
        self.assertFalse(torch.isinf(x_norm).any().item())

        x_rec = revin_multi(x_norm, mode="denorm", stats=stats)
        self.assertFalse(torch.isnan(x_rec).any().item())
        self.assertFalse(torch.isinf(x_rec).any().item())

        # Check per-channel relative reconstruction error
        for c in range(C):
            col_orig = x_multi[:, :, c]
            col_rec = x_rec[:, :, c]
            abs_err = (col_orig - col_rec).abs().max().item()
            denom = max(col_orig.abs().max().item(), 1.0)
            rel_err = abs_err / denom
            self.assertLess(
                rel_err, 1e-6,
                f"Heterogeneous channel {c} relative error {rel_err:.2e} exceeds 1e-6"
            )


class TestZeroCrossingSafeDenominatorProtection(unittest.TestCase):
    """
    Challenge 3: Test zero-crossing affine parameters (gamma = 0, gamma = -1e-5).
    """

    def setUp(self):
        torch.manual_seed(42)

    def test_safe_gamma_clamping_property(self):
        """
        Verify that _get_safe_gamma() strictly guarantees |safe_gamma| >= 1e-4
        for all possible real values of gamma.
        """
        revin = RevIN(num_features=1, affine=True, safe_gamma_eps=1e-4)

        test_gammas = [
            0.0, -0.0, 1e-12, -1e-12, 1e-5, -1e-5, 5e-5, -5e-5,
            1e-4, -1e-4, 0.5, -0.5, 1.0, -1.0, 100.0, -100.0
        ]

        for g_val in test_gammas:
            revin.gamma.data.fill_(g_val)
            safe_g = revin._get_safe_gamma()

            # Magnitude must be at least safe_gamma_eps
            self.assertGreaterEqual(
                safe_g.abs().item(), 1e-4 - 1e-9,
                f"Clamping failure for gamma={g_val}: |safe_gamma|={safe_g.abs().item()}"
            )

            # Sign must be preserved (positive for >= 0, negative for < 0)
            if g_val >= 0.0:
                self.assertGreater(safe_g.item(), 0.0)
            else:
                self.assertLess(safe_g.item(), 0.0)

    def test_legacy_revin_singularity_reproduction(self):
        """
        Empirically confirm that the legacy RevIN formulation (denom = gamma + eps)
        fails with NaN/Inf when gamma = -1e-5 (where eps = 1e-5).
        """
        gamma = torch.tensor(-1e-5, requires_grad=True)
        beta = torch.tensor(0.5, requires_grad=True)
        eps = 1e-5

        x_norm = torch.randn(4, 96, 1)
        denom = gamma + eps  # -1e-5 + 1e-5 = 0.0
        x_rec = (x_norm - beta) / denom

        # Must produce NaN or Inf in legacy formula
        has_singularity = torch.isnan(x_rec).any().item() or torch.isinf(x_rec).any().item()
        self.assertTrue(
            has_singularity,
            "Legacy RevIN should have failed with NaN/Inf at gamma = -eps"
        )

        loss = (x_rec ** 2).sum()
        loss.backward()
        self.assertTrue(
            torch.isnan(gamma.grad).any().item() or torch.isinf(gamma.grad).any().item(),
            "Legacy RevIN gradient should have exploded to Inf/NaN"
        )

    def test_master_safe_denominator_robustness(self):
        """
        Verify that the Master RevIN implementation produces strictly finite
        values and finite gradients at gamma = 0.0 and gamma = -1e-5.
        """
        critical_gammas = [0.0, -1e-5, 1e-5, -1e-4, 1e-4]

        for g_val in critical_gammas:
            revin = RevIN(num_features=1, affine=True, safe_gamma_eps=1e-4)
            revin.gamma.data.fill_(g_val)
            revin.beta.data.fill_(0.2)

            x = torch.randn(4, 96, 1, requires_grad=True)
            x_norm, stats = revin(x, mode="norm", return_stats=True)

            self.assertTrue(torch.isfinite(x_norm).all().item(), f"NaN/Inf in norm at gamma={g_val}")

            x_rec = revin(x_norm, mode="denorm", stats=stats)
            self.assertTrue(torch.isfinite(x_rec).all().item(), f"NaN/Inf in denorm at gamma={g_val}")

            # Test backward pass
            loss = (x_rec ** 2).sum()
            loss.backward()

            self.assertTrue(
                torch.isfinite(revin.gamma.grad).all().item(),
                f"NaN/Inf in gamma.grad at gamma={g_val}"
            )
            self.assertTrue(
                torch.isfinite(revin.beta.grad).all().item(),
                f"NaN/Inf in beta.grad at gamma={g_val}"
            )
            self.assertTrue(
                torch.isfinite(x.grad).all().item(),
                f"NaN/Inf in x.grad at gamma={g_val}"
            )

    def test_master_model_end_to_end_zero_crossing(self):
        """
        Verify that the full Decomp_TCWavKAN_Master model executes both forward
        and backward passes cleanly when RevIN gamma is set to 0.0 or -1e-5.
        """
        for g_val in [0.0, -1e-5]:
            model = Decomp_TCWavKAN_Master(sl=96, pl=96, d_model=32, n_layers=2)
            model.train()
            model.revin.gamma.data.fill_(g_val)

            x = torch.randn(4, 96, 1, requires_grad=True)
            y = model(x)

            self.assertTrue(
                torch.isfinite(y).all().item(),
                f"Full model produced NaN/Inf at gamma={g_val}"
            )

            loss = (y ** 2).mean()
            loss.backward()

            # Verify core gradients are finite
            self.assertTrue(
                torch.isfinite(model.revin.gamma.grad).all().item(),
                f"gamma.grad not finite at gamma={g_val}"
            )
            self.assertTrue(
                torch.isfinite(model.trend_linear.weight.grad).all().item(),
                f"trend_linear grad not finite at gamma={g_val}"
            )
            self.assertTrue(
                torch.isfinite(model.blocks[0].wavelet_bank.omega0.grad).all().item(),
                f"omega0 grad not finite at gamma={g_val}"
            )


def run_all_adversarial_suites():
    """Execute all test suites with verbose reporting."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite([
        loader.loadTestsFromTestCase(TestProposition1ContinuousRouting),
        loader.loadTestsFromTestCase(TestAdversarialRevINPathological),
        loader.loadTestsFromTestCase(TestZeroCrossingSafeDenominatorProtection),
    ])

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_all_adversarial_suites()
    sys.exit(0 if success else 1)
