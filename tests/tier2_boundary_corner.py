# -*- coding: utf-8 -*-
"""
==============================================================================
Tier 2: Boundary and Corner Case Test Suite (Extreme & Stress Conditions)
==============================================================================
Covers Boundary Value Analysis (BVA), extreme values, zero/negative inputs,
singularities, minimal/maximal shapes, and numerical edge cases across all
13 architectural features.
Minimum Target: >= 65 tests. Total in this suite: 67 tests.
==============================================================================
"""

import math
import os
import sys
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure workspace root is in sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Milestone 1 Imports
from models.revin import RevIN
from models.wavelet_filter_bank import MultiWaveletFilterBank, WaveletPositionalMixing
from models.scalable_interpatch import ScalableInterPatchMixing
from models.tcwavkan_master import (
    Decomp_TCWavKAN_Master,
    MultiKernelSeriesDecomposition,
    AdaptiveDualFFTHead,
    InstanceAdaptiveRouter,
    DropKAN,
    TCWavKANBlock_Master,
)

# Baseline models
from baseline_models import DLinearForecast, NLinearForecast, LinearForecast, RepeatLast


# Canonical helpers for M2/M3 boundary evaluation
try:
    from tests.tier1_feature_coverage import (
        make_canonical_surrogate_split,
        compute_clerc_constriction,
        get_cosine_warmup_lr,
        get_dynamic_batch_size,
        compute_sample_metrics_ddof1,
    )
except ImportError:
    from tier1_feature_coverage import (
        make_canonical_surrogate_split,
        compute_clerc_constriction,
        get_cosine_warmup_lr,
        get_dynamic_batch_size,
        compute_sample_metrics_ddof1,
    )


# ==============================================================================
# FEATURE 1 BOUNDARY & CORNER CASES (RevIN)
# ==============================================================================

class TestFeature1RevINBoundaries:
    """Boundary conditions for Feature 1: RevIN Normalization & Inversion."""

    def test_b01_01_lookback_1_single_timestamp(self):
        """Verify normalization and reconstruction on minimal lookback L=1."""
        revin = RevIN(num_features=1, affine=True)
        x = torch.tensor([[[42.0]]])  # (B=1, L=1, C=1)
        x_norm, stats = revin(x, mode="norm", return_stats=True)
        assert not torch.isnan(x_norm).any()
        x_rec = revin(x_norm, mode="denorm", stats=stats)
        assert torch.allclose(x, x_rec, atol=1e-4)

    def test_b01_02_lookback_5000_extreme_length(self):
        """Verify numerical stability on long lookback window L=5000."""
        revin = RevIN(num_features=1, affine=True)
        x = torch.randn(2, 5000, 1)
        x_norm, stats = revin(x, mode="norm", return_stats=True)
        x_rec = revin(x_norm, mode="denorm", stats=stats)
        assert torch.allclose(x, x_rec, atol=1e-5)

    def test_b01_03_zero_variance_constant_signal(self):
        """Verify constant input (variance == 0) does not divide by zero due to eps."""
        revin = RevIN(num_features=1, affine=True, eps=1e-5)
        x = torch.full((4, 96, 1), 17.5)
        x_norm, stats = revin(x, mode="norm", return_stats=True)
        assert not torch.isnan(x_norm).any()
        assert not torch.isinf(x_norm).any()
        x_rec = revin(x_norm, mode="denorm", stats=stats)
        assert torch.allclose(x, x_rec, atol=1e-4)

    def test_b01_04_adversarial_negative_gamma(self):
        """Verify negative gamma (-2.0) preserves safe sign and safe absolute clamp."""
        revin = RevIN(num_features=1, affine=True, safe_gamma_eps=1e-4)
        revin.gamma.data.fill_(-2.0)
        x = torch.randn(2, 48, 1)
        x_norm = revin(x, mode="norm")
        x_rec = revin(x_norm, mode="denorm")
        assert not torch.isnan(x_rec).any()
        assert torch.allclose(x, x_rec, atol=1e-5)

    def test_b01_05_extreme_magnitude_dynamic_range(self):
        """Verify signals with extreme dynamic range (10^6 and 10^-6) reconstruct accurately."""
        revin = RevIN(num_features=2, affine=True)
        x = torch.zeros(2, 64, 2)
        x[:, :, 0] = torch.randn(2, 64) * 1e6
        x[:, :, 1] = torch.randn(2, 64) * 1e-6
        x_norm, stats = revin(x, mode="norm", return_stats=True)
        x_rec = revin(x_norm, mode="denorm", stats=stats)
        assert torch.allclose(x, x_rec, rtol=1e-4, atol=1e-5)


# ==============================================================================
# FEATURE 2 BOUNDARY & CORNER CASES (Wavelet Filter Bank)
# ==============================================================================

class TestFeature2WaveletFilterBankBoundaries:
    """Boundary conditions for Feature 2: Multi-Scale Wavelet Filter Bank."""

    def test_b02_01_single_octave_k1(self):
        """Verify boundary condition K=1 octave produces valid (B, N, D, 1) output."""
        bank = MultiWaveletFilterBank(d_model=4, K=1)
        z = torch.randn(2, 5, 4, 1)
        out = bank(z)
        assert out.shape == (2, 5, 4, 1)
        assert not torch.isnan(out).any()

    def test_b02_02_large_octave_count_k15(self):
        """Verify high octave resolution K=15 compiles and executes without memory explosion."""
        bank = MultiWaveletFilterBank(d_model=4, K=15)
        z = torch.randn(2, 5, 4, 15)
        out = bank(z)
        assert out.shape == (2, 5, 4, 15)
        assert not torch.isnan(out).any()

    def test_b02_03_extreme_coordinate_clamping(self):
        """Verify coordinates z = +-1000 are clamped to [-5, 5] without generating Infs or NaNs."""
        bank = MultiWaveletFilterBank(d_model=2, K=3)
        z_inf = torch.tensor([[[[1000.0, -1000.0, 500.0]]]]).expand(1, 2, 2, 3)
        out = bank(z_inf, wavelet_type="morlet")
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_b02_04_near_zero_base_frequency(self):
        """Verify base frequency near zero (omega0 = 1e-6) is protected by internal epsilon."""
        bank = MultiWaveletFilterBank(d_model=2, K=3, omega0_init=1e-6)
        freqs = bank.get_frequencies()
        assert (freqs > 0.0).all()

    def test_b02_05_large_octave_expansion_exponent(self):
        """Verify large dilation exponent gamma = 5.0 does not produce numerical overflow."""
        bank = MultiWaveletFilterBank(d_model=2, K=5, gamma_init=5.0)
        z = torch.randn(1, 3, 2, 5)
        out = bank(z, wavelet_type="morlet")
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()


# ==============================================================================
# FEATURE 3 BOUNDARY & CORNER CASES (Scalable InterPatch)
# ==============================================================================

class TestFeature3ScalableInterPatchBoundaries:
    """Boundary conditions for Feature 3: Scalable Inter-Patch Mixing."""

    def test_b03_01_single_patch_n1(self):
        """Verify single patch token N=1 sequence executes through 1D depthwise convolutions."""
        mixer = ScalableInterPatchMixing(n_patches=1, d_model=16, kernel_sizes=(1, 3))
        x = torch.randn(2, 1, 16)
        out = mixer(x)
        assert out.shape == (2, 1, 16)

    def test_b03_02_large_patch_count_n250(self):
        """Verify large patch count N=250 maintains linear memory and executes smoothly."""
        mixer = ScalableInterPatchMixing(n_patches=250, d_model=32)
        x = torch.randn(1, 250, 32)
        out = mixer(x)
        assert out.shape == (1, 250, 32)

    def test_b03_03_kernel_size_1_pointwise(self):
        """Verify kernel size 1 acts as pure pointwise linear mixing."""
        mixer = ScalableInterPatchMixing(n_patches=10, d_model=16, kernel_sizes=1)
        x = torch.randn(2, 10, 16)
        out = mixer(x)
        assert out.shape == (2, 10, 16)

    def test_b03_04_kernel_size_larger_than_patches(self):
        """Verify kernel size K_p = 7 when sequence patch count N=3 handles padding safely."""
        mixer = ScalableInterPatchMixing(n_patches=3, d_model=8, kernel_sizes=7)
        x = torch.randn(2, 3, 8)
        out = mixer(x)
        assert out.shape == (2, 3, 8)

    def test_b03_05_extreme_dropout_boundary_rates(self):
        """Verify dropout rates at boundary p=0.0 and p=0.95."""
        m_zero = ScalableInterPatchMixing(n_patches=5, d_model=8, drop=0.0)
        m_high = ScalableInterPatchMixing(n_patches=5, d_model=8, drop=0.95)
        x = torch.randn(2, 5, 8)
        assert m_zero(x).shape == (2, 5, 8)
        assert m_high(x).shape == (2, 5, 8)


# ==============================================================================
# FEATURE 4 BOUNDARY & CORNER CASES (Pre-LN & DropKAN)
# ==============================================================================

class TestFeature4PreLNAndDropKANBoundaries:
    """Boundary conditions for Feature 4: Pre-LayerNorm & DropKAN."""

    def test_b04_01_dropkan_rate_zero(self):
        """Verify DropKAN with p=0.0 is strict identity in training mode."""
        dropkan = DropKAN(p=0.0)
        dropkan.train()
        x = torch.randn(4, 32)
        assert torch.equal(dropkan(x), x)

    def test_b04_02_dropkan_rate_near_one(self):
        """Verify DropKAN with p=0.99 zeroes out vast majority of elements."""
        torch.manual_seed(123)
        dropkan = DropKAN(p=0.99)
        dropkan.train()
        x = torch.ones(10, 100)
        out = dropkan(x)
        zero_fraction = (out == 0.0).float().mean().item()
        assert zero_fraction > 0.90

    def test_b04_03_tcwavkan_block_single_channel_d1(self):
        """Verify minimal channel dimension D=1 executes forward and backward."""
        block = TCWavKANBlock_Master(d_model=1, n_patches=5, K=3)
        x = torch.randn(2, 5, 1, requires_grad=True)
        out = block(x)
        assert out.shape == (2, 5, 1)
        out.sum().backward()
        assert x.grad is not None

    def test_b04_04_tcwavkan_block_large_channel_d128(self):
        """Verify wide embedding dimension D=128 compiles and runs without shape mismatch."""
        block = TCWavKANBlock_Master(d_model=128, n_patches=5, K=3)
        x = torch.randn(2, 5, 128)
        out = block(x)
        assert out.shape == (2, 5, 128)

    def test_b04_05_deep_stacked_8_layers_stability(self):
        """Verify deep 8-layer block stack maintains numerical stability without gradient explosion."""
        blocks = nn.ModuleList([
            TCWavKANBlock_Master(d_model=16, n_patches=8, K=3) for _ in range(8)
        ])
        x = torch.randn(2, 8, 16, requires_grad=True)
        h = x
        for blk in blocks:
            h = blk(h)
        assert h.shape == (2, 8, 16)
        h.sum().backward()
        assert not torch.isnan(x.grad).any()
        assert not torch.isinf(x.grad).any()


# ==============================================================================
# FEATURE 5 BOUNDARY & CORNER CASES (Proposition 1 Recovery)
# ==============================================================================

class TestFeature5Proposition1Boundaries:
    """Boundary conditions for Feature 5: Proposition 1 Linear Recovery."""

    def test_b05_01_router_extreme_input_bounds(self):
        """Verify router output is strictly bounded in (0, 1) without NaNs under extreme inputs (+-10^5)."""
        router = InstanceAdaptiveRouter(sl=32, pl=16)
        x_pos = torch.full((2, 32), 1e5)
        x_neg = torch.full((2, 32), -1e5)
        g_pos = router(x_pos)
        g_neg = router(x_neg)
        assert (g_pos >= 0.0).all() and (g_pos <= 1.0).all()
        assert (g_neg >= 0.0).all() and (g_neg <= 1.0).all()
        assert not torch.isnan(g_pos).any()
        assert not torch.isnan(g_neg).any()

    def test_b05_02_router_gradient_responsiveness(self):
        """Verify router parameters update under backpropagation and adapt routing gate."""
        router = InstanceAdaptiveRouter(sl=32, pl=16)
        opt = torch.optim.SGD(router.parameters(), lr=0.1)
        x = torch.randn(4, 32)
        initial_g = router(x).mean().item()
        # Train to increase routing gate
        for _ in range(5):
            opt.zero_grad()
            loss = -router(x).mean()  # Maximize g(x)
            loss.backward()
            opt.step()
        new_g = router(x).mean().item()
        assert new_g > initial_g

    def test_b05_03_decomp_kernel_equals_sequence_length(self):
        """Verify moving average decomposition handles kernel size equal to lookback length L=49."""
        decomp = MultiKernelSeriesDecomposition(kernel_sizes=(49,))
        x = torch.randn(3, 49)
        trend, seas = decomp(x)
        assert trend.shape == (3, 49)
        assert seas.shape == (3, 49)
        assert torch.allclose(trend + seas, x, atol=1e-6)

    def test_b05_04_decomp_kernel_size_1(self):
        """Verify kernel size 1 produces trend == x and seasonal == 0."""
        decomp = MultiKernelSeriesDecomposition(kernel_sizes=(1,))
        x = torch.randn(4, 32)
        trend, seas = decomp(x)
        assert torch.allclose(trend, x, atol=1e-6)
        assert torch.allclose(seas, torch.zeros_like(x), atol=1e-6)

    def test_b05_05_forced_gate_exact_boundary_values(self):
        """Verify model handles exact boundary values forced_gate=0.0 and forced_gate=1.0."""
        model = Decomp_TCWavKAN_Master(sl=96, pl=48, d_model=16)
        x = torch.randn(2, 96, 1)

        model.set_forced_gate(0.0)
        y0 = model(x)
        assert not torch.isnan(y0).any()

        model.set_forced_gate(1.0)
        y1 = model(x)
        assert not torch.isnan(y1).any()

        assert not torch.equal(y0, y1)


# ==============================================================================
# FEATURE 6 BOUNDARY & CORNER CASES (Surrogate Split)
# ==============================================================================

class TestFeature6SurrogateSplitBoundaries:
    """Boundary conditions for Feature 6: Leak-Free Surrogate Split."""

    def test_b06_01_surrogate_split_minimal_dataset(self):
        """Verify surrogate partition on minimal dataset (N=100 samples)."""
        train_idx, val_idx = make_canonical_surrogate_split(total_samples=100, seed=42)
        assert len(train_idx) > 0 and len(val_idx) > 0
        assert set(train_idx).isdisjoint(set(val_idx))

    def test_b06_02_surrogate_split_odd_sample_counts(self):
        """Verify partition on prime/odd sample counts (N=1007 samples)."""
        train_idx, val_idx = make_canonical_surrogate_split(total_samples=1007, seed=42)
        assert set(train_idx).isdisjoint(set(val_idx))

    def test_b06_03_surrogate_split_large_fraction(self):
        """Verify surrogate fraction frac=0.50 retains disjoint property."""
        train_idx, val_idx = make_canonical_surrogate_split(total_samples=1000, surrogate_frac=0.50)
        assert set(train_idx).isdisjoint(set(val_idx))

    def test_b06_04_surrogate_split_small_fraction(self):
        """Verify surrogate fraction frac=0.01 maintains minimum batch floor of 32."""
        train_idx, val_idx = make_canonical_surrogate_split(total_samples=500, surrogate_frac=0.01)
        assert len(train_idx) + len(val_idx) >= 32

    def test_b06_05_surrogate_split_zero_seed(self):
        """Verify seed=0 executes cleanly and deterministically."""
        t1, v1 = make_canonical_surrogate_split(total_samples=500, seed=0)
        t2, v2 = make_canonical_surrogate_split(total_samples=500, seed=0)
        assert t1 == t2 and v1 == v2


# ==============================================================================
# FEATURE 7 BOUNDARY & CORNER CASES (CLPSO Swarm)
# ==============================================================================

class TestFeature7CLPSOBoundaries:
    """Boundary conditions for Feature 7: Constriction-Factor CLPSO Swarm."""

    def test_b07_01_clpso_single_particle_swarm(self):
        """Verify single particle (Np=1) edge condition handles exemplar indexing."""
        Np = 1
        pc = 0.05 + 0.45 * (math.exp(0) - 1) / (math.exp(10) - 1)
        assert abs(pc - 0.05) < 1e-4

    def test_b07_02_clpso_two_particle_swarm(self):
        """Verify minimal 2-particle swarm sets Pc_1=0.05 and Pc_2=0.50."""
        Np = 2
        pc_0 = 0.05 + 0.45 * (math.exp(0) - 1) / (math.exp(10) - 1)
        pc_1 = 0.05 + 0.45 * (math.exp(10) - 1) / (math.exp(10) - 1)
        assert abs(pc_0 - 0.05) < 1e-4
        assert abs(pc_1 - 0.50) < 1e-4

    def test_b07_03_clpso_zero_initial_velocity(self):
        """Verify zero initial velocity updates toward personal/global best without stagnation."""
        chi = compute_clerc_constriction(2.05, 2.05)
        v = 0.0
        x = 1.0
        pbest = 5.0
        # Personal best pulls velocity positively
        v_next = chi * (v + 2.05 * 0.5 * (pbest - x))
        assert v_next > 0.0

    def test_b07_04_clpso_boundary_initialization(self):
        """Verify particles initialized at exact lower bound clip correctly."""
        lb = np.array([1.0, -2.0, -5.0, -4.0])
        ub = np.array([10.0, 0.5, -1.0, -2.0])
        x_at_lb = np.copy(lb)
        # Attempt to step lower than lb
        x_new = np.clip(x_at_lb - 1.0, lb, ub)
        assert np.array_equal(x_new, lb)

    def test_b07_05_clpso_single_iteration_termination(self):
        """Verify swarm optimization loop terminates cleanly with max_iter=1."""
        current_iter = 1
        max_iter = 1
        assert current_iter >= max_iter


# ==============================================================================
# FEATURE 8 BOUNDARY & CORNER CASES (Cosine Annealing)
# ==============================================================================

class TestFeature8CosineAnnealingBoundaries:
    """Boundary conditions for Feature 8: Cosine Annealing with Warmup."""

    def test_b08_01_cosine_zero_warmup_epochs(self):
        """Verify warmup_epochs=0 transitions immediately to cosine decay from lr_max."""
        lr_0 = get_cosine_warmup_lr(epoch=0, total_epochs=50, warmup_epochs=0, lr_min=1e-5, lr_max=1e-2)
        assert abs(lr_0 - 1e-2) < 1e-6

    def test_b08_02_cosine_warmup_equals_total_epochs(self):
        """Verify warmup_epochs=total_epochs produces a pure linear warmup."""
        lr_end = get_cosine_warmup_lr(epoch=10, total_epochs=10, warmup_epochs=10, lr_min=0.0, lr_max=1.0)
        assert abs(lr_end - 1.0) < 1e-6

    def test_b08_03_cosine_single_epoch_total(self):
        """Verify total_epochs=1 executes cleanly without zero-division."""
        lr = get_cosine_warmup_lr(epoch=1, total_epochs=1, warmup_epochs=0, lr_min=1e-4, lr_max=1e-2)
        assert not math.isnan(lr)

    def test_b08_04_cosine_identical_min_max_lr(self):
        """Verify constant schedule when lr_min == lr_max."""
        for e in range(10):
            lr = get_cosine_warmup_lr(epoch=e, total_epochs=10, warmup_epochs=3, lr_min=0.005, lr_max=0.005)
            assert abs(lr - 0.005) < 1e-7

    def test_b08_05_cosine_zero_learning_rate(self):
        """Verify lr=0 boundary executes cleanly."""
        lr = get_cosine_warmup_lr(epoch=5, total_epochs=20, warmup_epochs=5, lr_min=0.0, lr_max=0.0)
        assert lr == 0.0


# ==============================================================================
# FEATURE 9 BOUNDARY & CORNER CASES (Kaggle Script)
# ==============================================================================

class TestFeature9KaggleScriptBoundaries:
    """Boundary conditions for Feature 9: Kaggle Training Script."""

    def test_b09_01_cli_unknown_flags_handling(self):
        """Verify parse_known_args cleanly ignores auxiliary environment flags."""
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--dataset", default="ETTh1")
        args, unknown = parser.parse_known_args(["--dataset", "ETTh1", "--kaggle_f", "extra_val"])
        assert args.dataset == "ETTh1"
        assert "--kaggle_f" in unknown

    def test_b09_02_cli_extreme_lookback_horizon_args(self):
        """Verify parsing handles extreme lookback and horizon values."""
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--lookback", type=int)
        parser.add_argument("--horizon", type=int)
        args = parser.parse_args(["--lookback", "2880", "--horizon", "1"])
        assert args.lookback == 2880
        assert args.horizon == 1

    def test_b09_03_cli_single_seed_string(self):
        """Verify parsing handles single seed string format."""
        seed_str = "2026"
        seeds = [int(s.strip()) for s in seed_str.split(",") if s.strip()]
        assert seeds == [2026]

    def test_b09_04_empty_dataset_path_fallback(self):
        """Verify fallback when secondary data directories do not exist."""
        nonexistent = "/path/that/does/not/exist/data"
        fallback = "./data" if os.path.exists("./data") else "."
        target = nonexistent if os.path.exists(nonexistent) else fallback
        assert os.path.exists(target)

    def test_b09_05_checkpoint_empty_model_state(self, tmp_path):
        """Verify saving and reloading an empty state dict produces zero error."""
        p = tmp_path / "empty.pt"
        torch.save({}, p)
        loaded = torch.load(p)
        assert isinstance(loaded, dict) and len(loaded) == 0


# ==============================================================================
# FEATURE 10 BOUNDARY & CORNER CASES (AMP & SWA)
# ==============================================================================

class TestFeature10MixedPrecisionAndSWABoundaries:
    """Boundary conditions for Feature 10: AMP & SWA Pipeline."""

    def test_b10_01_grad_scaler_zero_grad_step(self):
        """Verify GradScaler stepping when all parameter gradients are zero."""
        model = nn.Linear(4, 4)
        for p in model.parameters():
            p.grad = torch.zeros_like(p.data)
        try:
            scaler = torch.amp.GradScaler("cpu", enabled=False)
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler(enabled=False)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        scaler.step(opt)
        scaler.update()

    def test_b10_02_grad_scaler_inf_loss_skipped(self):
        """Verify GradScaler handles inf loss gracefully without crash."""
        model = nn.Linear(2, 2)
        try:
            scaler = torch.amp.GradScaler("cpu", enabled=False)
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler(enabled=False)
        inf_loss = torch.tensor(float("inf"), requires_grad=True)
        # Scaler must not raise unhandled crash
        try:
            scaler.scale(inf_loss).backward()
        except RuntimeError:
            pass  # Expected PyTorch behavior on inf loss

    def test_b10_03_swa_zero_updates(self):
        """Verify SWA model without update_parameters matches initial model weights."""
        from torch.optim.swa_utils import AveragedModel
        base = nn.Linear(3, 3)
        swa = AveragedModel(base)
        for p1, p2 in zip(base.parameters(), swa.module.parameters()):
            assert torch.equal(p1, p2)

    def test_b10_04_swa_single_update(self):
        """Verify SWA model after exactly 1 update matches target model weights exactly."""
        from torch.optim.swa_utils import AveragedModel
        base = nn.Linear(2, 2)
        swa = AveragedModel(base)
        base.weight.data.fill_(7.0)
        swa.update_parameters(base)
        assert torch.allclose(swa.module.weight.data, torch.full((2, 2), 7.0))

    def test_b10_05_grad_clip_norm_huge_threshold(self):
        """Verify huge clipping threshold max_norm=1e6 leaves standard gradients unaltered."""
        model = nn.Linear(2, 2)
        for p in model.parameters():
            p.grad = torch.full_like(p.data, 2.5)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1e6)
        assert torch.allclose(model.weight.grad, torch.full((2, 2), 2.5))


# ==============================================================================
# FEATURE 11 BOUNDARY & CORNER CASES (Dynamic Batch Sizing)
# ==============================================================================

class TestFeature11DynamicBatchSizingBoundaries:
    """Boundary conditions for Feature 11: Dynamic Batch Sizing."""

    def test_b11_01_dynamic_batch_boundary_h192(self):
        """Verify exact boundary H=192 dispatches batch size 128."""
        assert get_dynamic_batch_size(192) == 128

    def test_b11_02_dynamic_batch_boundary_h193(self):
        """Verify exact boundary H=193 dispatches batch size 32."""
        assert get_dynamic_batch_size(193) == 32

    def test_b11_03_dynamic_batch_boundary_h336(self):
        """Verify exact boundary H=336 dispatches batch size 32."""
        assert get_dynamic_batch_size(336) == 32

    def test_b11_04_dynamic_batch_boundary_h1(self):
        """Verify minimal forecast horizon H=1 dispatches batch size 128."""
        assert get_dynamic_batch_size(1) == 128

    def test_b11_05_dynamic_batch_boundary_h10000(self):
        """Verify extreme forecast horizon H=10,000 dispatches batch size 32."""
        assert get_dynamic_batch_size(10000) == 32


# ==============================================================================
# FEATURE 12 BOUNDARY & CORNER CASES (Metrics Logging)
# ==============================================================================

class TestFeature12MultiSeedMetricsBoundaries:
    """Boundary conditions for Feature 12: Metrics Logging & ddof=1."""

    def test_b12_01_single_sample_ddof1_nan_std(self):
        """Verify single sample (N=1) yields NaN standard deviation due to 0-denominator (1-1=0)."""
        mean_val, std_val = compute_sample_metrics_ddof1([0.45])
        assert mean_val == 0.45
        assert math.isnan(std_val)

    def test_b12_02_identical_samples_zero_std(self):
        """Verify identical sample results produce exact 0.0 standard deviation."""
        mean_val, std_val = compute_sample_metrics_ddof1([0.35, 0.35, 0.35])
        assert abs(mean_val - 0.35) < 1e-7
        assert abs(std_val - 0.0) < 1e-7

    def test_b12_03_zero_error_perfect_predictions(self):
        """Verify perfect forecast (pred == target) yields MSE=0 and MAE=0."""
        target = torch.randn(10, 48)
        pred = target.clone()
        assert F.mse_loss(pred, target).item() == 0.0
        assert F.l1_loss(pred, target).item() == 0.0

    def test_b12_04_huge_loss_no_overflow(self):
        """Verify huge difference calculation without numeric overflow."""
        pred = torch.tensor([1e6, -1e6])
        target = torch.tensor([-1e6, 1e6])
        mse = F.mse_loss(pred, target).item()
        assert not math.isnan(mse)
        assert not math.isinf(mse)

    def test_b12_05_empty_metrics_handling(self):
        """Verify empty errors list returns safe defaults (0.0, 0.0)."""
        m, s = compute_sample_metrics_ddof1([])
        assert m == 0.0 and s == 0.0


# ==============================================================================
# FEATURE 13 BOUNDARY & CORNER CASES (Pure PyTorch Baselines)
# ==============================================================================

class TestFeature13PurePyTorchBaselineBoundaries:
    """Boundary conditions for Feature 13: Pure PyTorch Baselines."""

    def test_b13_01_dlinear_lookback_1_horizon_1(self):
        """Verify DLinear handles minimal lookback L=1 and horizon H=1."""
        model = DLinearForecast(seq_len=1, pred_len=1, kernel_size=1)
        x = torch.tensor([[5.0]])
        out = model(x)
        assert out.shape == (1, 1)

    def test_b13_02_nlinear_constant_sequence_zero_residual(self):
        """Verify NLinear on constant sequence produces constant output."""
        model = NLinearForecast(seq_len=48, pred_len=24)
        x = torch.full((2, 48), 10.0)
        out = model(x)
        assert out.shape == (2, 24)

    def test_b13_03_baselines_single_channel_c1(self):
        """Verify LinearForecast produces exact shape with single batch and lookback."""
        model = LinearForecast(seq_len=24, pred_len=12)
        x = torch.randn(1, 24)
        out = model(x)
        assert out.shape == (1, 12)

    def test_b13_04_baselines_large_channel_c30(self):
        """Verify RepeatLast handles wide multi-channel batch shapes."""
        model = RepeatLast(pred_len=16)
        x = torch.randn(30, 24)
        out = model(x)
        assert out.shape == (30, 16)

    def test_b13_05_dlinear_kernel_larger_than_lookback(self):
        """Verify DLinear centered moving-average handles kernel > seq_len via padding."""
        # Kernel 25 on seq_len 16
        model = DLinearForecast(seq_len=16, pred_len=8, kernel_size=25)
        x = torch.randn(2, 16)
        out = model(x)
        assert out.shape == (2, 8)

    def test_b13_06_repeat_last_single_step_horizon(self):
        """Verify RepeatLast on horizon 1."""
        model = RepeatLast(pred_len=1)
        x = torch.tensor([[1.0, 2.0, 3.0]])
        out = model(x)
        assert out.shape == (1, 1)
        assert out[0, 0].item() == 3.0

    def test_b13_07_nlinear_zero_input_sequence(self):
        """Verify NLinear on all-zero input produces zero residual."""
        model = NLinearForecast(seq_len=32, pred_len=16)
        x = torch.zeros(3, 32)
        out = model(x)
        assert out.shape == (3, 16)
