# -*- coding: utf-8 -*-
"""
==============================================================================
Empirical Adversarial Verification Suite: Swarm Dynamics & Scheduler Fidelity
==============================================================================
Milestone 2 Challenger 2 Harness (m2_kan_challenger_2)

This suite rigorously challenges:
  1. Clerc Constriction Velocity Boundedness & Asymptotic Damping:
     - Pure Clerc constriction spectral contraction (rho(A) = sqrt(chi) ≈ 0.8543 < 1)
     - Extreme velocity initialization (v = 1e5, -1e5, 1e8, -1e8)
     - Rapid trajectory damping toward attractor without runaway explosion
     - CLPSOSwarm velocity update clamping to v_max = 0.20 * (ub - lb)
     - Critical bifurcation testing: phi = 4.0001 vs phi = 4.10 vs phi = 6.00 vs phi <= 4.0 (rejection)
  2. Strict Search Boundary Enforcement:
     - Boundary repulsion & clamping when particles are at exact bounds (pos = lb, pos = ub)
     - Impulsive outward forcing (v = -1e9, +1e9)
     - 1000-step stochastic violent impulse injection
     - Non-symmetric, all-negative, and degenerate bound configurations
     - Invariance of pbest_positions and gbest_position within [lb, ub]
  3. Scheduler Step Fidelity & Mathematical Continuity:
     - Edge case: epoch < 0 (negative learning rate anomaly audit)
     - Edge case: epoch > total_epochs (unbounded cosine oscillation / rebound audit)
     - Edge case: warmup_epochs = 0 (immediate cosine decay without zero division)
     - Edge case: warmup_epochs == total_epochs & warmup_epochs > total_epochs
     - Mathematical C0 continuity assertion across the warmup transition boundary
     - PyTorch optimizer state synchronization across 60+ epochs
==============================================================================
"""

import math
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

from optim.clpso_surrogate import (
    compute_clerc_constriction,
    compute_comprehensive_learning_probabilities,
    CLPSOSwarm,
    get_cosine_warmup_lr,
    CosineWarmupScheduler,
)


class TestClercConstrictionDynamics(unittest.TestCase):
    """
    Challenge 1: Verify velocity boundedness under Clerc constriction factor.
    """

    def test_1_1_clerc_factor_precision_and_bifurcation(self):
        """Verify mathematical precision of chi and rejection of non-convergent phi <= 4.0."""
        # Canonical Clerc: c1 = c2 = 2.05 => phi = 4.10
        c1, c2 = 2.05, 2.05
        phi = c1 + c2
        chi = compute_clerc_constriction(c1, c2)
        expected_chi = 2.0 / abs(2.0 - phi - math.sqrt(phi * phi - 4.0 * phi))
        self.assertAlmostEqual(chi, 0.729843788, places=6)
        self.assertAlmostEqual(chi, expected_chi, places=9)

        # Rejection of critical bifurcation boundary phi = 4.0
        with self.assertRaises(ValueError):
            compute_clerc_constriction(2.0, 2.0)

        # Rejection of sub-critical unstable regime phi < 4.0
        with self.assertRaises(ValueError):
            compute_clerc_constriction(1.5, 2.0)
        with self.assertRaises(ValueError):
            compute_clerc_constriction(0.5, 1.0)

        # Near-critical limit: phi = 4.0001
        chi_near = compute_clerc_constriction(2.00005, 2.00005)
        self.assertTrue(0.95 < chi_near < 1.0, f"Expected chi near 1.0, got {chi_near}")

        # Strong constriction: phi = 6.0
        chi_strong = compute_clerc_constriction(3.0, 3.0)
        self.assertTrue(0.0 < chi_strong < 0.5, f"Expected strong damping, got {chi_strong}")

    def test_1_2_pure_clerc_spectral_damping_extreme_velocity(self):
        """
        Verify that pure Clerc constriction (WITHOUT external velocity clamping)
        strictly damps extreme velocities v0 = 10^5 and 10^8 without runaway explosion.
        Spectral radius rho = sqrt(chi) ≈ 0.8543 < 1.
        """
        chi = compute_clerc_constriction(2.05, 2.05)
        c1, c2 = 2.05, 2.05
        target = 2.0

        for v0 in [1e5, -1e5, 1e8, -1e8]:
            v = v0
            x = 0.0
            trajectory_v = [v]
            trajectory_x = [x]

            # 150 iterations of deterministic unconstrained Clerc dynamic system
            for step in range(150):
                # Expected deterministic attractor update (r1 = r2 = 0.5)
                v = chi * (v + c1 * 0.5 * (target - x) + c2 * 0.5 * (target - x))
                x = x + v
                trajectory_v.append(v)
                trajectory_x.append(x)

            # Checkpoints
            v_init = abs(v0)
            v_30 = abs(trajectory_v[30])
            v_60 = abs(trajectory_v[60])
            v_100 = abs(trajectory_v[100])
            v_final = abs(trajectory_v[-1])

            # Monotonic envelope contraction
            self.assertLess(v_30, v_init, f"Failed damping at step 30 for v0={v0}")
            self.assertLess(v_60, v_30, f"Failed damping at step 60 for v0={v0}")
            if abs(v0) <= 1e5:
                self.assertLess(v_100, 1e-2, f"Expected sub-unit velocity at step 100 for v0={v0}, got {v_100}")
            else:
                self.assertLess(v_100, 10.0, f"Expected >1e7 damping at step 100 for v0={v0}, got {v_100}")
            self.assertLess(v_final, 1e-2, f"Expected final velocity < 1e-2 for v0={v0}, got {v_final}")
            self.assertAlmostEqual(trajectory_x[-1], target, places=1)

    def test_1_3_swarm_extreme_velocity_initialization_damping(self):
        """
        Test CLPSOSwarm when particles are initialized with extreme velocities v = 1e5.
        Verify immediate single-step bounding to v_max and rapid multi-generation convergence.
        """
        swarm = CLPSOSwarm(n_particles=10, n_iterations=15, seed=123)
        swarm.init_swarm()

        # Inject extreme velocities
        swarm.velocities[:] = 1e5
        self.assertTrue((swarm.velocities == 1e5).all())

        target = 0.5 * (swarm.lb + swarm.ub)

        def quadratic_fitness(p: np.ndarray) -> float:
            return float(np.sum((p - target) ** 2))

        # Single step execution
        swarm.step(quadratic_fitness)

        # Immediately bounded by v_max
        for d in range(swarm.dim):
            self.assertTrue(
                (np.abs(swarm.velocities[:, d]) <= swarm.v_max[d] + 1e-9).all(),
                f"Velocity exceeding v_max at dim {d}: {swarm.velocities[:, d]} vs {swarm.v_max[d]}",
            )
            self.assertTrue(
                (swarm.positions[:, d] >= swarm.lb[d] - 1e-9).all()
                and (swarm.positions[:, d] <= swarm.ub[d] + 1e-9).all(),
                f"Position out of bounds at dim {d}",
            )

        # Multi-generation optimization from extreme velocities
        best_p, best_f = swarm.optimize(quadratic_fitness, verbose=False)
        self.assertFalse(math.isnan(best_f) or math.isinf(best_f))
        self.assertLess(best_f, 1.0, f"Swarm failed to converge from extreme velocities: best_f={best_f}")
        self.assertTrue((best_p >= swarm.lb).all() and (best_p <= swarm.ub).all())


class TestSearchBoundaryEnforcement(unittest.TestCase):
    """
    Challenge 2: Verify search boundary enforcement under adversarial conditions.
    """

    def test_2_1_boundary_clamping_from_extreme_velocities(self):
        """
        Force particles directly onto boundaries and attempt to eject them with ±1e9 velocities.
        """
        swarm = CLPSOSwarm(n_particles=8, n_iterations=3, seed=42)
        swarm.init_swarm()

        def dummy_fitness(p: np.ndarray) -> float:
            return float(np.sum(p ** 2))

        # Scenario A: All particles placed at lower bound, outward impulse v = -1e9
        swarm.positions[:] = swarm.lb.copy()
        swarm.velocities[:] = -1e9
        swarm.step(dummy_fitness)

        self.assertTrue(
            (swarm.positions >= swarm.lb).all(),
            f"Particles breached lower bound: {swarm.positions.min() - swarm.lb.min()}",
        )
        self.assertTrue(
            np.allclose(swarm.positions, swarm.lb),
            "Particles failed to clamp exactly at lower bound",
        )

        # Scenario B: All particles placed at upper bound, outward impulse v = +1e9
        swarm.positions[:] = swarm.ub.copy()
        swarm.velocities[:] = 1e9
        swarm.step(dummy_fitness)

        self.assertTrue(
            (swarm.positions <= swarm.ub).all(),
            f"Particles breached upper bound: {swarm.positions.max() - swarm.ub.max()}",
        )
        self.assertTrue(
            np.allclose(swarm.positions, swarm.ub),
            "Particles failed to clamp exactly at upper bound",
        )

    def test_2_2_stochastic_violent_impulses_1000_steps(self):
        """
        Inject 1000 consecutive steps of massive random velocity impulses U(-1e7, 1e7).
        Assert that positions, pbest, and gbest never leak outside [lb, ub].
        """
        swarm = CLPSOSwarm(n_particles=12, n_iterations=5, seed=999)
        swarm.init_swarm()

        def random_fitness(p: np.ndarray) -> float:
            return float(np.sum((p - 4.5) ** 2))

        for step in range(1000):
            # Adversarial impulse injection
            swarm.velocities = np.random.uniform(-1e7, 1e7, size=swarm.velocities.shape)
            swarm.step(random_fitness)

            # Invariant 1: positions in [lb, ub]
            pos_valid = (swarm.positions >= swarm.lb).all() and (swarm.positions <= swarm.ub).all()
            self.assertTrue(pos_valid, f"Position bound violation at step {step}")

            # Invariant 2: velocities in [-v_max, v_max]
            vel_valid = (np.abs(swarm.velocities) <= swarm.v_max + 1e-12).all()
            self.assertTrue(vel_valid, f"Velocity v_max violation at step {step}")

            # Invariant 3: pbest_positions in [lb, ub]
            pbest_valid = (swarm.pbest_positions >= swarm.lb).all() and (swarm.pbest_positions <= swarm.ub).all()
            self.assertTrue(pbest_valid, f"Pbest bound violation at step {step}")

            # Invariant 4: gbest_position in [lb, ub]
            gbest_valid = (swarm.gbest_position >= swarm.lb).all() and (swarm.gbest_position <= swarm.ub).all()
            self.assertTrue(gbest_valid, f"Gbest bound violation at step {step}")

    def test_2_3_pathological_boundary_configurations(self):
        """
        Test non-symmetric, all-negative, and narrow search spaces.
        """
        # Case A: All negative bounds (e.g. log_alpha in [-10, -5])
        lb_neg = [-10.0, -8.0, -6.0, -4.0]
        ub_neg = [-5.0, -3.0, -2.0, -1.0]
        swarm_neg = CLPSOSwarm(n_particles=6, lb=lb_neg, ub=ub_neg, seed=77)
        swarm_neg.init_swarm()
        self.assertTrue((swarm_neg.positions >= lb_neg).all() and (swarm_neg.positions <= ub_neg).all())

        best_p, _ = swarm_neg.optimize(lambda p: float(np.sum(p ** 2)), verbose=False)
        self.assertTrue((best_p >= lb_neg).all() and (best_p <= ub_neg).all())

        # Case B: Zero-width bound (lb == ub)
        lb_zero = [3.0, 3.0, 3.0, 3.0]
        ub_zero = [3.0, 3.0, 3.0, 3.0]
        swarm_zero = CLPSOSwarm(n_particles=4, lb=lb_zero, ub=ub_zero, seed=77)
        swarm_zero.init_swarm()
        self.assertTrue(np.allclose(swarm_zero.positions, 3.0))
        self.assertTrue(np.allclose(swarm_zero.v_max, 0.0))

        swarm_zero.step(lambda p: float(np.sum(p ** 2)))
        self.assertTrue(np.allclose(swarm_zero.positions, 3.0))
        self.assertTrue(np.allclose(swarm_zero.velocities, 0.0))


class TestSchedulerStepFidelityAndContinuity(unittest.TestCase):
    """
    Challenge 3: Verify scheduler step fidelity, edge cases, and continuity.
    """

    def test_3_1_scheduler_edge_case_negative_epoch(self):
        """
        Edge case: epoch < 0.
        Empirically verify behavior when epoch < 0:
        get_cosine_warmup_lr(-1) linearly extrapolates past 0 into negative LR!
        """
        total_epochs = 60
        warmup_epochs = 5
        lr_min = 1e-5
        lr_max = 5e-3

        lr_neg1 = get_cosine_warmup_lr(-1, total_epochs, warmup_epochs, lr_min, lr_max)
        lr_neg5 = get_cosine_warmup_lr(-5, total_epochs, warmup_epochs, lr_min, lr_max)

        # Empirical observation: returns negative learning rate
        self.assertLess(lr_neg1, 0.0, f"Expected negative lr for epoch=-1, got {lr_neg1}")
        self.assertAlmostEqual(lr_neg1, -0.000988, places=6)
        self.assertLess(lr_neg5, lr_neg1)

        # Audit PyTorch wrapper construction safety:
        # In CosineWarmupScheduler.__init__, last_epoch starts at -1, but self.step()
        # is immediately invoked, advancing to last_epoch = 0.
        dummy = nn.Linear(2, 1)
        opt = torch.optim.AdamW(dummy.parameters(), lr=lr_max)
        sched = CosineWarmupScheduler(opt, total_epochs=60, warmup_epochs=5, lr_min=lr_min)
        # Verify initial learning rate is safely at epoch 0 (lr_min)
        self.assertAlmostEqual(sched.get_last_lr()[0], lr_min, places=7)

        # But if an explicit step(-1) is forced:
        sched.step(-1)
        self.assertLess(sched.get_last_lr()[0], 0.0, "Forced step(-1) produces negative LR anomaly")

    def test_3_2_scheduler_edge_case_post_total_epochs_rebound(self):
        """
        Edge case: epoch > total_epochs.
        Empirically verify that unclipped cosine formula causes LR to rebound and oscillate
        after total_epochs rather than remaining clamped at lr_min.
        """
        total_epochs = 60
        warmup_epochs = 5
        lr_min = 1e-5
        lr_max = 5e-3

        lr_60 = get_cosine_warmup_lr(60, total_epochs, warmup_epochs, lr_min, lr_max)
        lr_65 = get_cosine_warmup_lr(65, total_epochs, warmup_epochs, lr_min, lr_max)
        lr_115 = get_cosine_warmup_lr(115, total_epochs, warmup_epochs, lr_min, lr_max)
        lr_170 = get_cosine_warmup_lr(170, total_epochs, warmup_epochs, lr_min, lr_max)

        # Assertions on empirical trajectory
        self.assertAlmostEqual(lr_60, lr_min, places=7)
        # Rebound at epoch 65
        self.assertGreater(lr_65, lr_60, "LR did not rebound after total_epochs")
        # Full oscillation back to peak at epoch 115
        self.assertAlmostEqual(lr_115, lr_max, places=6)
        # Second cycle trough at epoch 170
        self.assertAlmostEqual(lr_170, lr_min, places=6)

    def test_3_3_scheduler_edge_case_warmup_zero(self):
        """
        Edge case: warmup_epochs = 0 (instant cosine decay).
        Verify absence of ZeroDivisionError and monotonic cosine decay from lr_max to lr_min.
        """
        total_epochs = 60
        warmup_epochs = 0
        lr_min = 1e-5
        lr_max = 5e-3

        lr_0 = get_cosine_warmup_lr(0, total_epochs, warmup_epochs, lr_min, lr_max)
        lr_60 = get_cosine_warmup_lr(60, total_epochs, warmup_epochs, lr_min, lr_max)

        self.assertAlmostEqual(lr_0, lr_max, places=7)
        self.assertAlmostEqual(lr_60, lr_min, places=7)

        # Strict monotonicity test across all epochs
        lrs = [get_cosine_warmup_lr(e, total_epochs, warmup_epochs, lr_min, lr_max) for e in range(total_epochs + 1)]
        for i in range(len(lrs) - 1):
            self.assertGreaterEqual(lrs[i], lrs[i + 1], f"Non-monotonic decay at epoch {i}")

    def test_3_4_scheduler_edge_case_warmup_equals_total_and_exceeds(self):
        """
        Edge cases: warmup_epochs == total_epochs and warmup_epochs > total_epochs.
        Verify division by zero protection via max(1, ...).
        """
        # Case A: warmup == total
        lr_0 = get_cosine_warmup_lr(0, 60, 60, 1e-5, 5e-3)
        lr_30 = get_cosine_warmup_lr(30, 60, 60, 1e-5, 5e-3)
        lr_60 = get_cosine_warmup_lr(60, 60, 60, 1e-5, 5e-3)
        self.assertAlmostEqual(lr_0, 1e-5, places=7)
        self.assertAlmostEqual(lr_30, 0.002505, places=6)
        self.assertAlmostEqual(lr_60, 5e-3, places=7)

        # Case B: warmup > total (e.g. warmup=70, total=60)
        lr_exceed_0 = get_cosine_warmup_lr(0, 60, 70, 1e-5, 5e-3)
        lr_exceed_60 = get_cosine_warmup_lr(60, 60, 70, 1e-5, 5e-3)
        lr_exceed_70 = get_cosine_warmup_lr(70, 60, 70, 1e-5, 5e-3)
        self.assertAlmostEqual(lr_exceed_0, 1e-5, places=7)
        self.assertTrue(1e-5 < lr_exceed_60 < 5e-3)
        self.assertAlmostEqual(lr_exceed_70, 5e-3, places=7)

    def test_3_5_scheduler_mathematical_continuity(self):
        """
        Verify C0 continuity at warmup boundary:
        lim_{eps -> 0+} f(W + eps) == f(W) == lim_{eps -> 0-} f(W - eps).
        """
        total_epochs = 60
        warmup_epochs = 5
        lr_min = 1e-5
        lr_max = 5e-3

        val_at_w = get_cosine_warmup_lr(warmup_epochs, total_epochs, warmup_epochs, lr_min, lr_max)
        self.assertAlmostEqual(val_at_w, lr_max, places=8)

        for eps in [1e-2, 1e-4, 1e-6]:
            val_left = get_cosine_warmup_lr(warmup_epochs - eps, total_epochs, warmup_epochs, lr_min, lr_max)
            val_right = get_cosine_warmup_lr(warmup_epochs + eps, total_epochs, warmup_epochs, lr_min, lr_max)

            diff_left = abs(val_at_w - val_left)
            diff_right = abs(val_right - val_at_w)

            self.assertLess(diff_left, eps * ((lr_max - lr_min) / warmup_epochs) * 1.5)
            self.assertLess(diff_right, eps * 1e-2)

    def test_3_6_pytorch_scheduler_multi_param_group_fidelity(self):
        """
        Verify PyTorch CosineWarmupScheduler with heterogeneous parameter groups
        (e.g. backbone lr=1e-3, head lr=5e-3).
        """
        total_epochs = 60
        warmup_epochs = 5
        lr_min = 1e-5

        dummy_backbone = nn.Linear(10, 10)
        dummy_head = nn.Linear(10, 2)

        opt = torch.optim.AdamW([
            {"params": dummy_backbone.parameters(), "lr": 1e-3},
            {"params": dummy_head.parameters(), "lr": 5e-3},
        ])

        sched = CosineWarmupScheduler(
            opt,
            total_epochs=total_epochs,
            warmup_epochs=warmup_epochs,
            lr_min=lr_min,
        )

        # Initial check
        lrs_0 = sched.get_last_lr()
        self.assertAlmostEqual(lrs_0[0], lr_min, places=7)
        self.assertAlmostEqual(lrs_0[1], lr_min, places=7)

        # Peak check at epoch 5
        for _ in range(5):
            sched.step()
        lrs_5 = sched.get_last_lr()
        self.assertAlmostEqual(lrs_5[0], 1e-3, places=7)
        self.assertAlmostEqual(lrs_5[1], 5e-3, places=7)

        # Decay check across remaining 55 epochs
        for _ in range(55):
            sched.step()
        lrs_60 = sched.get_last_lr()
        self.assertAlmostEqual(lrs_60[0], lr_min, places=7)
        self.assertAlmostEqual(lrs_60[1], lr_min, places=7)


if __name__ == "__main__":
    unittest.main()
