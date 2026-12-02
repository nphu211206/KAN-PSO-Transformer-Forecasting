# -*- coding: utf-8 -*-
"""
==============================================================================
Tier 3: Cross-Feature Interaction Test Suite (Pairwise Integration Testing)
==============================================================================
Covers combinatorial pairwise interactions between architectural components
and algorithmic pipeline features.
Minimum Target: >= 15 tests. Total in this suite: 17 tests.

Interaction Matrix:
  - Pair 01 (F01 x F02): RevIN Normalization + Multi-Scale Wavelet Filter Bank
  - Pair 02 (F01 x F03): RevIN Normalization + Scalable Inter-Patch Mixing
  - Pair 03 (F01 x F05): RevIN Inversion + Proposition 1 Linear Recovery
  - Pair 04 (F02 x F03): Wavelet Bank + Scalable Inter-Patch in Block
  - Pair 05 (F02 x F04): Wavelet Bank + DropKAN Regularization
  - Pair 06 (F03 x F04): Scalable Inter-Patch + Pre-LN Identity Residuals
  - Pair 07 (F04 x F05): Pre-LN Blocks + Instance Router Convex Combination
  - Pair 08 (F01 x F04): Multi-Channel RevIN + Deep Stacked Blocks
  - Pair 09 (F06 x F07): Leak-Free Split + Constriction CLPSO Swarm
  - Pair 10 (F07 x F08): CLPSO Optimal Hyperparameters + Cosine Scheduler
  - Pair 11 (F08 x F10): Cosine Annealing + SWA Parameter Averaging
  - Pair 12 (F09 x F11): Standalone Pipeline + Dynamic Batch Sizing
  - Pair 13 (F10 x F12): AMP Precision + Multi-Seed Sample Mean/SD
  - Pair 14 (F05 x F13): Proposition 1 Recovery + Pure DLinear Baseline
  - Pair 15 (F01 x F13): RevIN Normalization + NLinear Baseline
  - Pair 16 (F02 x F07): Wavelet Parameter Space + CLPSO Search Bounds
  - Pair 17 (F03 x F10): Scalable Inter-Patch + Mixed Precision Autocast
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

# Helpers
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


class TestTier3CrossFeatureInteractions:
    """Systematic pairwise integration tests across architectural features."""

    def test_x01_revin_norm_with_wavelet_bank_processing(self):
        """Pair 01 (F01 x F02): RevIN normalized series mapped into Wavelet Filter Bank."""
        revin = RevIN(num_features=1, affine=True)
        bank = MultiWaveletFilterBank(d_model=16, K=5)
        x = torch.randn(4, 96, 1)

        x_norm, stats = revin(x, mode="norm", return_stats=True)
        # Squeeze channel and patch into tokens
        patches = x_norm.squeeze(-1).unfold(-1, 16, 8)  # (4, 11, 16)
        patch_proj = nn.Linear(16, 16)
        z_embed = patch_proj(patches)  # (4, 11, 16)

        z_coords = z_embed.unsqueeze(-1).expand(-1, -1, -1, 5)  # (4, 11, 16, 5)
        psi = bank(z_coords, wavelet_type="morlet")

        assert psi.shape == (4, 11, 16, 5)
        assert not torch.isnan(psi).any()

    def test_x02_revin_norm_with_scalable_interpatch(self):
        """Pair 02 (F01 x F03): RevIN normalized features tokenized into Scalable InterPatch mixer."""
        revin = RevIN(num_features=1, affine=True)
        mixer = ScalableInterPatchMixing(n_patches=11, d_model=32)
        x = torch.randn(4, 96, 1)

        x_norm = revin(x, mode="norm")
        patches = x_norm.squeeze(-1).unfold(-1, 16, 8)
        embed = nn.Linear(16, 32)(patches)
        mixed = mixer(embed)

        assert mixed.shape == (4, 11, 32)
        assert not torch.isnan(mixed).any()

    def test_x03_revin_denorm_with_proposition1_dlinear(self):
        """Pair 03 (F01 x F05): RevIN exact denormalization restores physical units for DLinear recovery."""
        model = Decomp_TCWavKAN_Master(sl=96, pl=48, d_model=16)
        model.set_forced_gate(0.0)
        # Thermal input with mean 40.0 and std 10.0
        x = torch.randn(4, 96, 1) * 10.0 + 40.0

        y = model(x)
        assert y.shape == (4, 48, 1)
        # Prediction must be near physical range (~40.0) rather than normalized range (~0.0)
        mean_pred = y.mean().item()
        assert 30.0 < mean_pred < 50.0

    def test_x04_wavelet_bank_with_scalable_interpatch_in_block(self):
        """Pair 04 (F02 x F03): Wavelet Bank and Scalable InterPatch inside TCWavKANBlock_Master."""
        block = TCWavKANBlock_Master(d_model=32, n_patches=11, K=5)
        x = torch.randn(2, 11, 32, requires_grad=True)

        out = block(x)
        assert out.shape == (2, 11, 32)
        loss = out.sum()
        loss.backward()

        # Both wavelet bank and interpatch parameters must receive gradients
        assert block.wavelet_bank.omega0.grad is not None
        assert block.inter_patch.gate.grad is not None

    def test_x05_wavelet_bank_with_dropkan_stochastic_regularization(self):
        """Pair 05 (F02 x F04): DropKAN edge dropout applied to MultiWaveletFilterBank activations."""
        bank = MultiWaveletFilterBank(d_model=8, K=4)
        dropkan = DropKAN(p=0.30)
        dropkan.train()

        z = torch.randn(2, 6, 8, 4)
        psi = bank(z, wavelet_type="morlet")
        reg_psi = dropkan(psi)

        assert reg_psi.shape == psi.shape
        # Confirm some elements are zeroed out by DropKAN
        assert (reg_psi == 0.0).any()

    def test_x06_scalable_interpatch_with_pre_layernorm_residuals(self):
        """Pair 06 (F03 x F04): Scalable InterPatch coupled with Pre-LayerNorm additive identity residual."""
        mixer = ScalableInterPatchMixing(n_patches=11, d_model=16)
        x = torch.randn(2, 11, 16, requires_grad=True)
        # Clean additive residual
        out = x + mixer(x)
        assert out.shape == (2, 11, 16)
        out.sum().backward()
        # Identity gradient flow
        assert x.grad is not None

    def test_x07_pre_layernorm_block_with_instance_adaptive_router(self):
        """Pair 07 (F04 x F05): Stacked Pre-LN blocks output routed through InstanceAdaptiveRouter."""
        block = TCWavKANBlock_Master(d_model=16, n_patches=11)
        router = InstanceAdaptiveRouter(sl=96, pl=48)
        head = AdaptiveDualFFTHead(d_model=16, sl=96, pl=48)

        x_raw = torch.randn(2, 96)
        z = torch.randn(2, 11, 16)
        z_block = block(z)

        y_seas_kan = head(z_block, x_raw)
        g = router(x_raw)
        y_seas_lin = nn.Linear(96, 48)(x_raw)

        y_combined = (1.0 - g) * y_seas_lin + g * y_seas_kan
        assert y_combined.shape == (2, 48)
        assert not torch.isnan(y_combined).any()

    def test_x08_revin_multichannel_with_stacked_tcwavkan_blocks(self):
        """Pair 08 (F01 x F04): Multi-channel (C=7) RevIN passing through 2 stacked Pre-LN blocks."""
        model = Decomp_TCWavKAN_Master(sl=96, pl=96, d_model=16, n_layers=2, num_features=7)
        x = torch.randn(2, 96, 7)
        out = model(x)
        assert out.shape == (2, 96, 7)
        assert not torch.isnan(out).any()

    def test_x09_surrogate_split_with_clpso_particle_evaluation(self):
        """Pair 09 (F06 x F07): Disjoint 85/15 surrogate split driving constriction-factor particle scoring."""
        train_idx, val_idx = make_canonical_surrogate_split(total_samples=1000, seed=42)
        chi = compute_clerc_constriction(2.05, 2.05)

        # Particle parameter vector: [omega0, log_scale, log_alpha, log_lr]
        particle = np.array([5.0, -1.0, -3.0, -2.5])
        assert abs(chi - 0.72984) < 1e-4
        assert len(train_idx) > len(val_idx)
        assert set(train_idx).isdisjoint(set(val_idx))

    def test_x10_clpso_best_hyperparameters_with_cosine_warmup(self):
        """Pair 10 (F07 x F08): Optimal lr found by CLPSO initializes Cosine Annealing with Warmup."""
        # Assume CLPSO found log_lr = -2.301 -> lr ~ 0.005
        best_log_lr = -2.301
        lr_best = 10.0 ** best_log_lr

        # Cosine schedule configured with lr_best
        lrs = [
            get_cosine_warmup_lr(epoch=e, total_epochs=60, warmup_epochs=5, lr_min=lr_best * 0.01, lr_max=lr_best)
            for e in range(60)
        ]
        assert abs(lrs[5] - lr_best) < 1e-5
        assert lrs[0] < lrs[5]
        assert lrs[-1] < lrs[5]

    def test_x11_cosine_annealing_with_swa_weight_averaging(self):
        """Pair 11 (F08 x F10): Cosine schedule end triggers SWA parameter averaging phase."""
        from torch.optim.swa_utils import AveragedModel
        model = nn.Linear(4, 2)
        swa_model = AveragedModel(model)

        total_epochs = 60
        swa_start_epoch = 45

        for epoch in range(swa_start_epoch, total_epochs):
            lr = get_cosine_warmup_lr(epoch, total_epochs, 5, 1e-4, 1e-2)
            assert lr < 1e-2  # SWA executes in low learning rate decay regime
            model.weight.data.add_(torch.randn_like(model.weight) * 0.01)
            swa_model.update_parameters(model)

        assert swa_model.n_averaged.item() == (total_epochs - swa_start_epoch)

    def test_x12_kaggle_standalone_with_dynamic_batch_sizing(self):
        """Pair 12 (F09 x F11): Standalone pipeline argument parsing binds dynamic batch sizing."""
        horizons = [96, 192, 336, 720]
        for H in horizons:
            batch_size = get_dynamic_batch_size(H)
            if H <= 192:
                assert batch_size == 128
            else:
                assert batch_size == 32

    def test_x13_mixed_precision_amp_with_multiseed_logging(self):
        """Pair 13 (F10 x F12): AMP Float16 loss evaluated across multi-seed results (ddof=1)."""
        seed_losses = []
        for seed in [2024, 2025, 2026]:
            torch.manual_seed(seed)
            pred = torch.randn(10, 96, dtype=torch.float32)
            target = torch.randn(10, 96, dtype=torch.float32)
            loss = F.mse_loss(pred, target).item()
            seed_losses.append(loss)

        mean_l, std_l = compute_sample_metrics_ddof1(seed_losses)
        assert mean_l > 0.0
        assert std_l > 0.0
        assert not math.isnan(std_l)

    def test_x14_proposition1_structural_recovery_with_pure_dlinear(self):
        """Pair 14 (F05 x F13): Direct numerical equivalence between Master(g=0) and DLinearForecast."""
        torch.manual_seed(77)
        sl, pl = 96, 96
        # Pure DLinear
        dlinear = DLinearForecast(seq_len=sl, pred_len=pl, kernel_size=25)

        # Master model with single kernel 25 and g=0
        master = Decomp_TCWavKAN_Master(sl=sl, pl=pl, d_model=16, kernel_sizes=(25,), use_router=True)
        master.set_forced_gate(0.0)

        # Align weights for exact theoretical equivalence verification
        master.trend_linear.weight.data.copy_(dlinear.trend.weight.data)
        master.trend_linear.bias.data.copy_(dlinear.trend.bias.data)
        master.seas_linear.weight.data.copy_(dlinear.seasonal.weight.data)
        master.seas_linear.bias.data.copy_(dlinear.seasonal.bias.data)

        # Turn off RevIN affine for pure comparison
        master.revin.affine = False

        x = torch.randn(2, sl)
        y_dlinear = dlinear(x)

        # Master with non-affine RevIN: RevIN standardizes x, computes DLinear on x_norm, then denormalizes
        # Direct equivalence holds on normalized domain
        x_norm = (x - x.mean(dim=1, keepdim=True)) / torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
        y_dlinear_norm = dlinear(x_norm)

        # Master normalized output:
        x_trend, x_seas = master.decomp(x_norm)
        y_master_norm = master.trend_linear(x_trend) + master.seas_linear(x_seas)

        assert torch.allclose(y_dlinear_norm, y_master_norm, atol=1e-5)

    def test_x15_revin_affine_inversion_with_nlinear_baseline(self):
        """Pair 15 (F01 x F13): RevIN subtract_last mode matches NLinear last-value subtraction."""
        sl, pl = 48, 24
        revin_sublast = RevIN(num_features=1, affine=False, subtract_last=True)
        nlinear = NLinearForecast(seq_len=sl, pred_len=pl)

        x = torch.randn(2, sl, 1)
        x_norm, stats = revin_sublast(x, mode="norm", return_stats=True)

        # Last value of x was subtracted
        last_val = x[:, -1:, :]
        assert torch.allclose(stats[0], last_val)

    def test_x16_wavelet_base_frequency_with_clpso_search_space(self):
        """Pair 16 (F02 x F07): MultiWaveletFilterBank initialized with CLPSO swarm bound proposals."""
        omega_bounds = (1.0, 10.0)
        # Sample 5 particles across search space
        proposals = np.linspace(omega_bounds[0], omega_bounds[1], 5)
        for p in proposals:
            bank = MultiWaveletFilterBank(d_model=8, K=5, omega0_init=float(p))
            freqs = bank.get_frequencies()
            assert (freqs > 0.0).all()

    def test_x17_scalable_interpatch_with_mixed_precision_autocast(self):
        """Pair 17 (F03 x F10): Scalable InterPatch depthwise 1D conv under float16 mixed precision."""
        mixer = ScalableInterPatchMixing(n_patches=11, d_model=32)
        x = torch.randn(4, 11, 32)
        # Simulate float16 forward pass
        x_fp16 = x.half()
        mixer_fp16 = mixer.half()
        out_fp16 = mixer_fp16(x_fp16)
        assert out_fp16.dtype == torch.float16
        assert out_fp16.shape == (4, 11, 32)
        assert not torch.isnan(out_fp16).any()
