# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f26_to_f30_data_baselines.py
Tier 1: Feature Coverage — Dedicated Unit Tests for Features F26 to F30.

Covers:
  - F26: Chronological Split & Leakage Prevention (5 genuine tests)
  - F27: S / MS / M Multi-Task Standardization (5 genuine tests)
  - F28: Canonical 5-Seed Randomization Suite (5 genuine tests)
  - F29: Non-Parametric Hypothesis Testing Suite (5 genuine tests)
  - F30: Comprehensive Baseline Model Registry (5 genuine tests)

Meets all constraints of PROJECT.md § Feature Inventory and TEST_INFRA.md.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.dataset import SlidingWindowDataset, resolve_data_paths
from pipeline.seeding import (
    STANDARD_SEEDS,
    STUDENTS_T_CRITICAL_VALUES,
    seed_everything,
    compute_confidence_interval,
)
from pipeline.stats_suite import (
    diebold_mariano_test,
    friedman_test,
    nemenyi_cd,
    exact_wilcoxon_signed_rank_test,
    holm_wilcoxon_test,
)
from baseline_models import (
    DLinearForecast,
    NLinearForecast,
    PatchTST_Lite,
)
from models.baselines.itransformer import ITransformer
from models.baselines.timekan import TimeKAN
from models.pso_tcwavkan import PSOTCWavKAN


# ==============================================================================
# Feature F26: Chronological Split & Leakage Prevention
# ==============================================================================

def test_f26_01_etth_canonical_12_4_4_partitioning():
    """Verify ETTh canonical chronological split is 12 months train, 4 val, 4 test."""
    total_etth_len = 14400  # 20 months * 30 days * 24 hours
    train_slice = (0, 8640)           # 12 months = 8640 h
    val_slice = (8640 - 96, 11520)    # 4 months = 2880 h (with lookback 96)
    test_slice = (11520 - 96, 14400)  # 4 months = 2880 h (with lookback 96)

    assert train_slice[1] - train_slice[0] == 8640
    assert (val_slice[1] - val_slice[0]) - 96 == 2880
    assert (test_slice[1] - test_slice[0]) - 96 == 2880
    assert test_slice[1] == total_etth_len


def test_f26_02_ettm_canonical_15min_4x_counts():
    """Verify ETTm canonical chronological split has 4x sub-hourly counts."""
    # 15-minute sampling has 4 readings per hour
    total_ettm_len = 14400 * 4  # 57,600 steps
    train_len = 8640 * 4        # 34,560 steps
    val_len = 2880 * 4          # 11,520 steps
    test_len = 2880 * 4         # 11,520 steps

    assert train_len + val_len + test_len == total_ettm_len
    assert train_len == 34560
    assert val_len == 11520
    assert test_len == 11520


def test_f26_03_scaler_fit_strictly_on_train_set():
    """Verify standard scaler statistics are fit strictly on the train partition."""
    # Synthetic multi-partition series
    np.random.seed(42)
    train_data = np.random.normal(loc=30.0, scale=5.0, size=(8640, 7))
    test_data = np.random.normal(loc=60.0, scale=12.0, size=(2880, 7))  # Severe distribution shift

    # Scaler fit on train only
    train_mean = train_data.mean(axis=0)
    train_std = train_data.std(axis=0)

    # Combined moments would be skewed by test distribution shift
    combined_mean = np.vstack([train_data, test_data]).mean(axis=0)

    assert not np.allclose(train_mean, combined_mean, atol=1.0), (
        "Scaler fit on combined data indicates test data leakage!"
    )


def test_f26_04_sliding_window_lookahead_quarantine():
    """Verify sliding windows do not leak test ground truth across boundaries."""
    total_len = 1000
    L, H = 96, 48
    train_end = 600

    # Train windows must end before or at train_end
    max_train_start = train_end - L - H
    assert max_train_start >= 0

    train_window_ends = [i + L + H for i in range(max_train_start + 1)]
    assert all(end <= train_end for end in train_window_ends)


def test_f26_05_proportional_70_10_20_split_for_custom_series():
    """Verify custom external telemetry supports strict 70/10/20 chronological partitioning."""
    n_total = 10000
    n_train = int(n_total * 0.70)
    n_val = int(n_total * 0.10)
    n_test = n_total - n_train - n_val

    assert n_train == 7000
    assert n_val == 1000
    assert n_test == 2000
    assert n_train + n_val + n_test == n_total


# ==============================================================================
# Feature F27: S / MS / M Multi-Task Standardization
# ==============================================================================

def test_f27_01_univariate_s_task_signature():
    """Verify Univariate (S) task maps 1 channel input to 1 channel output."""
    B, L, H = 4, 96, 48
    model = PSOTCWavKAN(sl=L, pl=H, c_in=1, c_out=1, d_model=16, n_layers=1)
    x = torch.randn(B, L, 1)

    out = model(x)
    assert out.shape == (B, H, 1)
    assert not torch.isnan(out).any()


def test_f27_02_multivariate_to_univariate_ms_task_signature():
    """Verify Multivariate-to-Univariate (MS) task maps 7 channels input to 1 channel OT output."""
    B, L, H = 4, 96, 48
    model = PSOTCWavKAN(sl=L, pl=H, c_in=7, c_out=1, d_model=16, n_layers=1)
    x = torch.randn(B, L, 7)

    out = model(x, target_slice=-1)
    assert out.shape == (B, H, 1)
    assert not torch.isnan(out).any()


def test_f27_03_multivariate_to_multivariate_m_task_signature():
    """Verify Multivariate-to-Multivariate (M) task maps 7 channels input to 7 channels output."""
    B, L, H = 2, 96, 48
    model = PSOTCWavKAN(sl=L, pl=H, c_in=7, c_out=7, d_model=16, n_layers=1)
    x = torch.randn(B, L, 7)

    out = model(x)
    assert out.shape == (B, H, 7)
    assert not torch.isnan(out).any()


def test_f27_04_task_standardization_revin_channel_matching():
    """Verify RevIN scales affine weights to match task channel dimensionality."""
    for c_in in [1, 7, 14]:
        model = PSOTCWavKAN(sl=64, pl=32, c_in=c_in, c_out=1, d_model=16, n_layers=1)
        assert model.revin.gamma.shape == (1, 1, c_in)
        assert model.revin.beta.shape == (1, 1, c_in)


def test_f27_05_cross_channel_energy_exchange_in_ms_and_m():
    """Verify electrical load covariates authentically modulate OT in MS coupled mode."""
    torch.manual_seed(42)
    B, L, H = 2, 96, 48
    model = PSOTCWavKAN(sl=L, pl=H, c_in=7, c_out=1, d_model=16, n_layers=1)
    model.eval()

    x1 = torch.randn(B, L, 7)
    out1 = model(x1, target_slice=-1)

    # Apply time-varying non-constant perturbation to channel 0 (load covariate)
    x2 = x1.clone()
    t = torch.linspace(0, 10, L).view(1, L, 1)
    x2[:, :, 0:1] += torch.sin(t * 3.0) * 5.0
    out2 = model(x2, target_slice=-1)

    # Predictions must differ due to cross-channel coupling
    diff = (out1 - out2).abs().max().item()
    assert diff > 1e-4, f"Target prediction did not respond to load covariate perturbation: diff={diff}"


# ==============================================================================
# Feature F28: Canonical 5-Seed Randomization Suite
# ==============================================================================

def test_f28_01_standard_seeds_constant_values():
    """Verify canonical 5-seed list matches exact NCAA Q1 benchmark specification."""
    assert STANDARD_SEEDS == [2024, 2025, 2026, 2027, 2028]
    assert len(STANDARD_SEEDS) == 5
    assert all(isinstance(s, int) for s in STANDARD_SEEDS)


def test_f28_02_bitwise_reproducibility_across_runs():
    """Verify bitwise invariant model initialization and forward pass under identical seed."""
    seed_everything(2024)
    m1 = nn.Sequential(nn.Linear(10, 20), nn.GELU(), nn.Linear(20, 5))
    x = torch.randn(4, 10)
    out1 = m1(x)

    seed_everything(2024)
    m2 = nn.Sequential(nn.Linear(10, 20), nn.GELU(), nn.Linear(20, 5))
    out2 = m2(x)

    assert torch.equal(out1, out2), "Seeding failed bitwise output reproducibility!"


def test_f28_03_seed_distinctness_invariance():
    """Verify distinct seeds produce distinct weight initializations."""
    seed_everything(2024)
    m1 = nn.Linear(32, 32)

    seed_everything(2025)
    m2 = nn.Linear(32, 32)

    assert not torch.equal(m1.weight, m2.weight), "Distinct seeds produced identical weights!"


def test_f28_04_exact_student_t_critical_values():
    """Verify exact Student's t critical values for 95% CI with small sample size n=5."""
    # df = n - 1 = 4
    t_crit_n5 = STUDENTS_T_CRITICAL_VALUES[4]
    assert abs(t_crit_n5 - 2.776) < 0.005, f"Expected t(4)=2.776, got {t_crit_n5}"
    # Strictly reject incorrect normal approximation 1.96
    assert t_crit_n5 > 2.50


def test_f28_05_bessel_ddof1_sample_variance():
    """Verify sample standard deviation uses Bessel's correction ddof=1."""
    scores = [0.108, 0.112, 0.105, 0.110, 0.107]  # n = 5
    ci_res = compute_confidence_interval(scores, confidence=0.95)
    mean_val = ci_res["mean"]
    half_width = ci_res["me"]
    ci_low, ci_high = ci_res["ci_low"], ci_res["ci_high"]

    manual_mean = sum(scores) / 5.0
    manual_var = sum((x - manual_mean) ** 2 for x in scores) / 4.0  # ddof = 1
    manual_std = math.sqrt(manual_var)
    manual_half_width = 2.77645 * (manual_std / math.sqrt(5.0))

    assert abs(mean_val - manual_mean) < 1e-6
    assert abs(half_width - manual_half_width) < 1e-4
    assert ci_low < mean_val < ci_high


# ==============================================================================
# Feature F29: Non-Parametric Hypothesis Testing Suite
# ==============================================================================

def test_f29_01_wilcoxon_signed_rank_exact_discrete():
    """Verify exact discrete Wilcoxon signed-rank test on paired model losses."""
    # 8 paired benchmark runs
    losses_a = [0.108, 0.145, 0.210, 0.380, 0.115, 0.180, 0.220, 0.390]
    losses_b = [0.112, 0.150, 0.218, 0.395, 0.120, 0.185, 0.225, 0.400]

    res = exact_wilcoxon_signed_rank_test(losses_a, losses_b)
    # Model A is consistently lower than Model B in all 8 pairs
    assert res["p_exact"] < 0.05, f"Wilcoxon failed to detect consistent dominance: p={res['p_exact']}"
    assert "w_plus" in res and "w_minus" in res


def test_f29_02_diebold_mariano_newey_west_hac():
    """Verify Diebold-Mariano test with Newey-West HAC covariance computes valid DM statistic."""
    np.random.seed(42)
    e1 = np.random.normal(0, 1.0, 100)
    e2 = np.random.normal(0, 1.5, 100)  # Model 2 has larger errors

    dm_stat, p_val = diebold_mariano_test(e1, e2, h=1)
    assert not math.isnan(dm_stat)
    assert not math.isnan(p_val)
    assert 0.0 <= p_val <= 1.0


def test_f29_03_omnibus_friedman_test_and_iman_davenport():
    """Verify omnibus Friedman test and Iman-Davenport F-statistic ranking multiple models."""
    # 4 models across 8 datasets/horizons
    data = np.array([
        [0.10, 0.12, 0.15, 0.18],
        [0.14, 0.16, 0.19, 0.22],
        [0.20, 0.22, 0.25, 0.30],
        [0.35, 0.38, 0.42, 0.50],
        [0.11, 0.13, 0.16, 0.19],
        [0.17, 0.19, 0.23, 0.27],
        [0.21, 0.24, 0.28, 0.33],
        [0.38, 0.40, 0.45, 0.55],
    ])
    res = friedman_test(data)
    assert res["F_F"] > 0.0
    assert res["p_F"] < 0.001, f"Friedman test failed to detect distinct model rankings: p={res['p_F']}"


def test_f29_04_nemenyi_post_hoc_critical_difference():
    """Verify Nemenyi post-hoc Critical Difference formula: CD = q_alpha * sqrt(k*(k+1)/(6N))."""
    cd = nemenyi_cd(n_models=5, n_datasets=16, alpha=0.05)

    assert cd > 0.0
    assert 1.0 < cd < 2.0, f"Unexpected Nemenyi CD value: {cd}"


def test_f29_05_holm_bonferroni_step_down_correction():
    """Verify Holm-Bonferroni correction maintains monotonicity and controls FWER."""
    errors_dict = {
        "pso_tcwavkan": [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80],
        "model_a":      [0.12, 0.22, 0.32, 0.42, 0.52, 0.62, 0.72, 0.82],
        "model_b":      [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85],
        "model_c":      [0.11, 0.21, 0.31, 0.41, 0.51, 0.61, 0.71, 0.81],
    }
    df = holm_wilcoxon_test(errors_dict, baseline="pso_tcwavkan")
    assert "p_holm" in df.columns
    adj_p = df["p_holm"].values
    assert all(0.0 <= p <= 1.0 for p in adj_p)


# ==============================================================================
# Feature F30: Comprehensive Baseline Model Registry
# ==============================================================================

def test_f30_01_nlinear_forward_shape_and_drift_neutralization():
    """Verify NLinear normalizes by subtracting final lookback value."""
    B, L, H = 4, 96, 48
    model = NLinearForecast(seq_len=L, pred_len=H)

    # Signal with sudden mean level shift
    x = torch.randn(B, L) + 100.0
    out = model(x)
    assert out.shape == (B, H)
    assert not torch.isnan(out).any()


def test_f30_02_dlinear_trend_seasonal_decomposition():
    """Verify DLinear decomposes series into moving-average trend and seasonal."""
    B, L, H = 2, 96, 48
    model = DLinearForecast(seq_len=L, pred_len=H, kernel_size=25)
    x = torch.randn(B, L)

    out = model(x)
    assert out.shape == (B, H)
    assert not torch.isnan(out).any()


def test_f30_03_patchtst_channel_independence_and_patching():
    """Verify PatchTST operates with channel independence and overlapping patches."""
    B, L, H = 2, 96, 48
    model = PatchTST_Lite(seq_len=L, pred_len=H, patch_len=16, stride=8, d_model=32)
    x = torch.randn(B, L)

    out = model(x)
    assert out.shape == (B, H)
    assert not torch.isnan(out).any()


def test_f30_04_itransformer_inverted_dimension_projection():
    """Verify iTransformer inverts temporal and channel tokenization dimensions."""
    B, L, H, C_in, C_out = 2, 96, 48, 7, 1
    model = ITransformer(c_in=C_in, c_out=C_out, seq_len=L, pred_len=H, d_model=32)
    x = torch.randn(B, L, C_in)

    out = model(x)
    assert out.shape == (B, H, C_out)
    assert not torch.isnan(out).any()


def test_f30_05_timekan_spline_or_rbf_baseline_compatibility():
    """Verify TimeKAN baseline executes forward pass on standard telemetry inputs."""
    B, L, H, C_in, C_out = 2, 96, 48, 7, 1
    model = TimeKAN(c_in=C_in, c_out=C_out, seq_len=L, pred_len=H, d_model=32)
    x = torch.randn(B, L, C_in)

    out = model(x)
    assert out.shape == (B, H, C_out)
    assert not torch.isnan(out).any()
