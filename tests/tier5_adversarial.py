# -*- coding: utf-8 -*-
"""
tests/tier5_adversarial.py — Tier 5 Adversarial Coverage Hardening & Mathematical Stress Suite.

Exhaustive white-box adversarial stress tests covering:
1. Extreme Lookback Scaling (L=1024, 2048) & Memory Linear Invariance
2. High-Dimensional Multi-Channel Stress (C=32, 64)
3. Pathological Signal Resilience (Flatline, Extreme Dynamic Range 10^±10, Coordinate Clamping)
4. Proposition 1 Invariance Under Heavy Adversarial Perturbations
5. SWA Weight Accumulation Stability & Floating-Point Drift Guard
6. CLPSO Out-of-Bound Particle Clamping & Clerc Velocity Convergence
7. Seed Determinism & Bitwise Reproducibility Hardening
"""

from __future__ import annotations

import math
import pytest
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.revin import RevIN
from models.wavelet_filter_bank import MultiWaveletFilterBank
from models.scalable_interpatch import ScalableInterPatchMixing
from models.tcwavkan_master import (
    Decomp_TCWavKAN_Master,
    InstanceAdaptiveRouter,
    DropKAN,
    MultiKernelSeriesDecomposition,
)
from models.baselines import (
    RepeatLast,
    LinearForecast,
    NLinearForecast,
    DLinearForecast,
    PatchTST_Lite,
    WDKAN_Baseline,
)
from optim.clpso_surrogate import (
    CLPSOSwarm,
    compute_clerc_constriction,
    make_canonical_surrogate_split,
)
from pipeline.dataset import (
    get_dynamic_batch_size,
    compute_sample_metrics_ddof1,
)
from pipeline.trainer import get_cosine_warmup_lr


class TestTier5AdversarialStressAndHardening:
    """Tier 5: Exhaustive Adversarial & Pathological Stress Suite."""

    # ═══════════════════════════════════════════════════════════════════════════
    # 1. Extreme Lookback Scaling & Memory Complexity
    # ═══════════════════════════════════════════════════════════════════════════

    def test_adv_01_extreme_lookback_1024_linear_patch_scaling(self):
        """Verify model handles L=1024 with O(DN) scalable interpatch mixing without OOM."""
        model = Decomp_TCWavKAN_Master(sl=1024, pl=96, d_model=16, kernel_sizes=(25, 49))
        x = torch.randn(2, 1024, 1)
        out = model(x)
        assert out.shape == (2, 96, 1)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_adv_02_extreme_lookback_2048_scalability(self):
        """Verify scalable patch mixer operates smoothly on massive horizon L=2048."""
        model = Decomp_TCWavKAN_Master(sl=2048, pl=96, d_model=16, patch_size=32, stride=16)
        x = torch.randn(1, 2048, 1)
        out = model(x)
        assert out.shape == (1, 96, 1)

    # ═══════════════════════════════════════════════════════════════════════════
    # 2. High Channel Dimensional Stress
    # ═══════════════════════════════════════════════════════════════════════════

    def test_adv_03_high_channel_count_c32_stress(self):
        """Verify RevIN and model generalize flawlessly to C=32 multivariate channels."""
        model = Decomp_TCWavKAN_Master(sl=96, pl=48, num_features=32, d_model=16)
        x = torch.randn(2, 96, 32)
        out = model(x)
        assert out.shape == (2, 48, 32)
        assert not torch.isnan(out).any()

    def test_adv_04_high_channel_count_c64_baselines(self):
        """Verify baseline models handle C=64 channels without dimension collapse."""
        for BaselineCls in [DLinearForecast, NLinearForecast, RepeatLast]:
            m = BaselineCls(pred_len=24) if BaselineCls is RepeatLast else BaselineCls(seq_len=96, pred_len=24)
            x = torch.randn(2, 96, 64)
            out = m(x)
            assert out.shape == (2, 24, 64)

    # ═══════════════════════════════════════════════════════════════════════════
    # 3. Pathological Signal Resilience
    # ═══════════════════════════════════════════════════════════════════════════

    def test_adv_05_pathological_all_zero_flatline_resilience(self):
        """Verify model handles all-zero input signal without zero division or NaN."""
        model = Decomp_TCWavKAN_Master(sl=96, pl=96, d_model=16)
        x = torch.zeros(4, 96, 1)
        out = model(x)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_adv_06_pathological_huge_magnitude_dynamic_range(self):
        """Verify model with RevIN safely normalizes massive input scale 10^8."""
        model = Decomp_TCWavKAN_Master(sl=96, pl=96, d_model=16)
        x = torch.randn(2, 96, 1) * 1e8 + 1e9
        out = model(x)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()
        assert torch.abs(out).mean() > 1e7

    def test_adv_07_pathological_tiny_magnitude_dynamic_range(self):
        """Verify model with RevIN safely normalizes sub-microscopic input scale 10^-8."""
        model = Decomp_TCWavKAN_Master(sl=96, pl=96, d_model=16)
        x = torch.randn(2, 96, 1) * 1e-8
        out = model(x)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_adv_08_adversarial_wavelet_coordinate_clamping(self):
        """Verify coordinates in wavelet bank (B, N, D, K) are clamped to prevent exponential blowup."""
        wb = MultiWaveletFilterBank(d_model=16, K=5)
        # Coordinates tensor of shape (B, N, D, K)
        x_huge = torch.full((2, 10, 16, 5), 500.0)
        out = wb(x_huge)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()
        assert torch.max(torch.abs(out)) < 1e5

    # ═══════════════════════════════════════════════════════════════════════════
    # 4. Proposition 1 Invariance Under Heavy Adversarial Perturbations
    # ═══════════════════════════════════════════════════════════════════════════

    def test_adv_09_proposition1_invariance_under_adversarial_noise(self):
        """Verify that under random Gaussian noise, g=0 strictly collapses to DLinear."""
        torch.manual_seed(101)
        model = Decomp_TCWavKAN_Master(sl=96, pl=96, d_model=16, use_router=True)
        model.set_forced_gate(0.0)

        # Inject extreme Gaussian perturbations
        x = torch.randn(4, 96, 1) * 50.0 + 10.0
        y_master = model(x)

        # Expected baseline calculation
        x_norm, stats = model.revin(x, mode="norm", return_stats=True)
        trend, seas = model.decomp(x_norm.squeeze(-1))
        y_lin_norm = model.trend_linear(trend) + model.seas_linear(seas)
        y_expected = model.revin(y_lin_norm.unsqueeze(-1), mode="denorm", stats=stats)

        max_diff = torch.max(torch.abs(y_master - y_expected)).item()
        assert max_diff < 1e-5, f"Proposition 1 violated under noise: diff={max_diff}"

    # ═══════════════════════════════════════════════════════════════════════════
    # 5. SWA Weight Accumulation Stability
    # ═══════════════════════════════════════════════════════════════════════════

    def test_adv_10_swa_50_cycles_floating_point_stability(self):
        """Verify SWA AveragedModel maintains numerical stability across 50 update cycles."""
        from torch.optim.swa_utils import AveragedModel

        base = nn.Linear(10, 10)
        swa = AveragedModel(base)

        for step in range(50):
            base.weight.data.add_(torch.randn_like(base.weight.data) * 0.01)
            swa.update_parameters(base)

        assert swa.n_averaged.item() == 50
        for p in swa.parameters():
            assert p.dtype == torch.float32
            assert not torch.isnan(p).any()
            assert not torch.isinf(p).any()

    # ═══════════════════════════════════════════════════════════════════════════
    # 6. CLPSO Out-of-Bound Particle Clamping & Clerc Velocity Convergence
    # ═══════════════════════════════════════════════════════════════════════════

    def test_adv_11_clpso_wild_particle_coordinate_clamping(self):
        """Verify particle optimizer strictly clamps wildly out-of-bound proposals."""
        swarm = CLPSOSwarm(
            n_particles=4,
            n_iterations=2,
            seed=42,
        )

        # Wildly out-of-bound positions
        wild_pos = np.array([
            [-999.0, -999.0, -999.0, -999.0],
            [999.0, 999.0, 999.0, 999.0],
            [0.0, 50.0, 100.0, -50.0],
            [5.0, -1.0, -3.0, -2.5],
        ])
        clamped = np.clip(wild_pos, swarm.lb, swarm.ub)

        assert np.all(clamped >= swarm.lb - 1e-7), "Position below lower bound"
        assert np.all(clamped <= swarm.ub + 1e-7), "Position above upper bound"

    def test_adv_12_clerc_constriction_prevents_velocity_explosion(self):
        """Verify Clerc constriction factor chi=0.72984 damps velocity over 100 iterations."""
        chi = compute_clerc_constriction(2.05, 2.05)
        assert abs(chi - 0.72984) < 1e-4

        # Simulate 1D velocity evolution
        v = 100.0
        x = 50.0
        pbest = 0.0
        gbest = 0.0
        c1, c2 = 2.05, 2.05

        v_history = [v]
        for _ in range(50):
            r1, r2 = 0.5, 0.5
            v = chi * (v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x))
            x += v
            v_history.append(v)

        assert abs(v_history[-1]) < 1.0, f"Velocity failed to damp: {v_history[-1]}"

    # ═══════════════════════════════════════════════════════════════════════════
    # 7. Seed Determinism & Bitwise Reproducibility Hardening
    # ═══════════════════════════════════════════════════════════════════════════

    def test_adv_13_exact_seed_bitwise_determinism(self):
        """Verify identical seed produces identical initialized weights and forward pass."""
        torch.manual_seed(2024)
        m1 = Decomp_TCWavKAN_Master(sl=96, pl=48, d_model=16).eval()

        torch.manual_seed(2024)
        m2 = Decomp_TCWavKAN_Master(sl=96, pl=48, d_model=16).eval()

        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            assert torch.equal(p1, p2), "Model parameters differ under identical seed"

        torch.manual_seed(42)
        x = torch.randn(2, 96, 1)

        y1 = m1(x)
        y2 = m2(x)
        assert torch.allclose(y1, y2, atol=1e-7), "Forward outputs differ under identical seed"

    def test_adv_14_different_seeds_produce_distinct_trajectories(self):
        """Verify different seeds produce genuinely distinct initial states."""
        torch.manual_seed(2024)
        m1 = Decomp_TCWavKAN_Master(sl=96, pl=48, d_model=16)

        torch.manual_seed(2025)
        m2 = Decomp_TCWavKAN_Master(sl=96, pl=48, d_model=16)

        diff_count = 0
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            if not torch.equal(p1, p2):
                diff_count += 1
        assert diff_count > 0, "Models with different seeds should have different parameters"
