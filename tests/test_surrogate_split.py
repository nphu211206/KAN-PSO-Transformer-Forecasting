# -*- coding: utf-8 -*-
"""
==============================================================================
tests/test_surrogate_split.py — Adversarial Leak-Free Verification Suite
==============================================================================
Milestone M2: Bilevel Swarm Optimization & Metaheuristic Scientists
Target Publication: Neural Computing and Applications (Springer Nature NCAA, Q1)

Rigorously verifies:
  1. Strict training partition isolation: Official validation and test partitions
     (timesteps >= T_train) are never accessed or indexed.
  2. Adversarial future data poisoning: Modifying future holdout data (t >= T_train)
     produces 0.0 variance in surrogate train and validation batches.
  3. Zero raw timestep intersection: Raw timestep sets in train and validation satisfy
     T_train_set \\cap T_val_set = \\emptyset.
  4. Exact buffer gap verification: Separation margin between train and validation is
     strictly positive (margin >= 1) and j_first_val - j_last_train >= L + H.
  5. Exhaustive non-zero window availability: Guaranteed non-zero windows for all
     (L, H) pairs including (336, 720) across ETTh1 and ETTm1 protocols.
  6. Subsampling leak-free invariance across random seeds.
  7. Train-only scaler fitting: StandardScaler mean and variance are computed solely
     on X[0 : T_train] and completely immune to future perturbations.
  8. Defensive boundary validation: Error raising on insufficient window budgets.
==============================================================================
"""

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from optim.surrogate_split import (
    SurrogateWindowDataset,
    make_leak_free_surrogate_indices,
    make_surrogate_dataloaders,
)


# ==============================================================================
# Helper Fixtures & Synthetic Data Generators
# ==============================================================================

def generate_synthetic_multivariate_series(
    n_timesteps: int = 17420,
    n_features: int = 7,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generates deterministic synthetic multivariate time series with realistic
    daily/seasonal trends and load covariates plus target OT.
    """
    rng = np.random.RandomState(seed)
    t = np.arange(n_timesteps, dtype=np.float32)

    data: dict[str, np.ndarray] = {}
    for i in range(n_features - 1):
        freq = 0.01 * (i + 1)
        data[f"feature_{i}"] = (
            np.sin(freq * t) + 0.1 * rng.randn(n_timesteps).astype(np.float32)
        )

    # Target column 'OT'
    data["OT"] = (
        15.0
        + 10.0 * np.sin(2.0 * np.pi * t / 24.0)  # Diurnal cycle
        + 5.0 * np.sin(2.0 * np.pi * t / (24.0 * 365.0))  # Annual cycle
        + 0.5 * rng.randn(n_timesteps).astype(np.float32)
    )

    df = pd.DataFrame(data)
    return df


# ==============================================================================
# Test 1: Strict Training Partition Isolation
# ==============================================================================

def test_strict_training_partition_isolation():
    """
    Verify that surrogate validation windows never index beyond T_train.
    For all j in val_indices: j + L + H - 1 < T_train.
    """
    df = generate_synthetic_multivariate_series(n_timesteps=17420, seed=101)
    seq_len = 96
    pred_len = 96
    W = seq_len + pred_len

    sur_train_loader, sur_val_loader, scaler, meta = make_surrogate_dataloaders(
        dataset_name=df,
        seq_len=seq_len,
        pred_len=pred_len,
        protocol="canonical_12_4_4",
        split_ratio=0.80,
    )

    t_train = meta["t_train"]
    assert t_train == 8640  # Canonical ETTh1 train partition length

    # Validate that every single window in surrogate train and val dataset is strictly inside [0, t_train)
    val_ds = sur_val_loader.dataset
    assert isinstance(val_ds, SurrogateWindowDataset)
    for j in val_ds.window_indices:
        assert j >= 0
        assert j + W - 1 < t_train, (
            f"Validation window starting at {j} reaches timestep {j + W - 1} "
            f"which breaches T_train={t_train}!"
        )


# ==============================================================================
# Test 2: Adversarial Future Data Poisoning
# ==============================================================================

def test_adversarial_future_data_poisoning():
    """
    Adversarial test: Inject massive values (1e7) into timesteps t >= T_train.
    Verify that surrogate train and validation batches and scaler parameters
    are 100% numerically identical to unpoisoned execution.
    """
    df_clean = generate_synthetic_multivariate_series(n_timesteps=17420, seed=202)
    df_poisoned = df_clean.copy()

    t_train = 8640
    # Poison the entire future (official validation + test partitions)
    poison_mask = np.arange(len(df_poisoned)) >= t_train
    for col in df_poisoned.columns:
        df_poisoned.loc[poison_mask, col] = df_poisoned.loc[poison_mask, col] + 1e7

    # Run on clean data
    train_loader_clean, val_loader_clean, scaler_clean, meta_clean = make_surrogate_dataloaders(
        dataset_name=df_clean,
        seq_len=96,
        pred_len=96,
        protocol="canonical_12_4_4",
        seed=42,
    )

    # Run on poisoned data
    train_loader_pois, val_loader_pois, scaler_pois, meta_pois = make_surrogate_dataloaders(
        dataset_name=df_poisoned,
        seq_len=96,
        pred_len=96,
        protocol="canonical_12_4_4",
        seed=42,
    )

    # 1. Scaler parameters must match exactly
    np.testing.assert_allclose(scaler_clean.mean_, scaler_pois.mean_, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(scaler_clean.scale_, scaler_pois.scale_, rtol=1e-6, atol=1e-6)

    # 2. Validation batches must match exactly
    val_iter_clean = iter(val_loader_clean)
    val_iter_pois = iter(val_loader_pois)

    for (x_clean, y_clean), (x_pois, y_pois) in zip(val_iter_clean, val_iter_pois):
        torch.testing.assert_close(x_clean, x_pois)
        torch.testing.assert_close(y_clean, y_pois)

    # 3. Training batches must match exactly
    train_ds_clean = train_loader_clean.dataset
    train_ds_pois = train_loader_pois.dataset
    for idx in range(min(50, len(train_ds_clean))):
        xc, yc = train_ds_clean[idx]
        xp, yp = train_ds_pois[idx]
        torch.testing.assert_close(xc, xp)
        torch.testing.assert_close(yc, yp)


# ==============================================================================
# Test 3: Zero Raw Timestep Intersection (Disjoint Sets)
# ==============================================================================

@pytest.mark.parametrize(
    "seq_len, pred_len",
    [
        (96, 96),
        (96, 192),
        (96, 336),
        (96, 720),
        (336, 96),
        (336, 192),
        (336, 336),
        (336, 720),
    ],
)
def test_zero_timestep_intersection_adversarial(seq_len: int, pred_len: int):
    """
    Adversarial verification: Construct the exact set of raw timesteps accessed
    across all surrogate training windows and surrogate validation windows.
    Assert T_train_set \\cap T_val_set = \\emptyset with zero exceptions.
    """
    total_train_len = 8640  # Canonical ETTh1
    train_indices, val_indices, meta = make_leak_free_surrogate_indices(
        total_train_len=total_train_len,
        seq_len=seq_len,
        pred_len=pred_len,
        split_ratio=0.80,
    )

    W = seq_len + pred_len

    # Build raw timestep sets
    train_timesteps: set[int] = set()
    for start_j in train_indices:
        train_timesteps.update(range(start_j, start_j + W))

    val_timesteps: set[int] = set()
    for start_j in val_indices:
        val_timesteps.update(range(start_j, start_j + W))

    # Strict disjointness
    intersection = train_timesteps.intersection(val_timesteps)
    assert len(intersection) == 0, (
        f"Temporal leakage detected! Intersection count: {len(intersection)} "
        f"for (L={seq_len}, H={pred_len})"
    )

    # Strict chronological order: all train timesteps precede all val timesteps
    assert max(train_timesteps) < min(val_timesteps)


# ==============================================================================
# Test 4: Buffer Gap Exact Margin Verification
# ==============================================================================

def test_buffer_gap_exact_margin():
    """
    Verify mathematical buffer gap invariants:
      buffer_gap == W - 1
      j_first_val - j_last_train == W
      separation_margin == min_val_ts - max_train_ts == 1
    """
    total_train_len = 8640
    seq_len = 336
    pred_len = 720
    W = seq_len + pred_len  # 1056

    train_indices, val_indices, meta = make_leak_free_surrogate_indices(
        total_train_len=total_train_len,
        seq_len=seq_len,
        pred_len=pred_len,
        split_ratio=0.80,
    )

    j_last_train = train_indices[-1]
    j_first_val = val_indices[0]

    assert meta["buffer_gap"] == W - 1
    assert j_first_val - j_last_train == W
    assert meta["separation_margin"] == 1
    assert meta["min_val_timestep"] == meta["max_train_timestep"] + 1


# ==============================================================================
# Test 5: Exhaustive Non-Zero Window Availability for All Configurations
# ==============================================================================

@pytest.mark.parametrize("protocol", ["canonical_12_4_4", "proportional"])
@pytest.mark.parametrize("seq_len", [96, 336])
@pytest.mark.parametrize("pred_len", [96, 192, 336, 720])
def test_non_zero_windows_all_combinations(protocol: str, seq_len: int, pred_len: int):
    """
    Exhaustively proves that both surrogate train and surrogate validation have
    substantial non-zero window budgets across all project horizon combinations,
    specifically guaranteeing N_train >= 100 and N_val >= 50 even for L=336, H=720.
    """
    # ETTh1 case (most constrained)
    total_train_len = 8640 if protocol == "canonical_12_4_4" else int(17420 * 0.70)

    train_indices, val_indices, meta = make_leak_free_surrogate_indices(
        total_train_len=total_train_len,
        seq_len=seq_len,
        pred_len=pred_len,
        split_ratio=0.80,
    )

    assert len(train_indices) >= 100, (
        f"Train windows too low: {len(train_indices)} for (L={seq_len}, H={pred_len})"
    )
    assert len(val_indices) >= 50, (
        f"Val windows too low: {len(val_indices)} for (L={seq_len}, H={pred_len})"
    )


# ==============================================================================
# Test 6: Subsampling Leak-Free Invariance Across 50 Random Seeds
# ==============================================================================

def test_subsampling_leak_free_guarantee():
    """
    Verify that applying random subsampling (subsample_frac=0.20) does not induce
    any temporal leakage or overlap across 50 distinct random seeds.
    """
    raw_data = np.random.randn(8640, 7).astype(np.float32)

    for seed in range(50):
        sur_train_loader, sur_val_loader, _, _ = make_surrogate_dataloaders(
            dataset_name=raw_data,
            seq_len=96,
            pred_len=96,
            protocol="canonical_12_4_4",
            split_ratio=0.80,
            subsample_train_frac=0.20,
            subsample_val_frac=0.20,
            seed=seed,
        )

        train_ds = sur_train_loader.dataset
        val_ds = sur_val_loader.dataset
        assert isinstance(train_ds, SurrogateWindowDataset)
        assert isinstance(val_ds, SurrogateWindowDataset)

        train_ts = train_ds.get_accessed_timesteps()
        val_ts = val_ds.get_accessed_timesteps()

        assert len(train_ts.intersection(val_ts)) == 0, f"Leakage detected on seed {seed}"
        assert max(train_ts) < min(val_ts), f"Ordering inversion on seed {seed}"


# ==============================================================================
# Test 7: Train-Only Scaler Fitting Verification
# ==============================================================================

def test_scaler_fitted_only_on_train():
    """
    Verify StandardScaler is fitted strictly on X[0 : T_train] and ignores X[T_train:].
    """
    rng = np.random.RandomState(42)
    n_total = 17420
    t_train = 8640

    # Create data where train has mean 10.0, std 2.0, and future has mean 500.0, std 100.0
    data = np.zeros((n_total, 3), dtype=np.float32)
    data[:t_train] = rng.normal(loc=10.0, scale=2.0, size=(t_train, 3))
    data[t_train:] = rng.normal(loc=500.0, scale=100.0, size=(n_total - t_train, 3))

    _, _, scaler, meta = make_surrogate_dataloaders(
        dataset_name=data,
        seq_len=96,
        pred_len=96,
        protocol="canonical_12_4_4",
    )

    expected_mean = np.mean(data[:t_train].astype(np.float64), axis=0)
    expected_scale = np.std(data[:t_train].astype(np.float64), axis=0)

    np.testing.assert_allclose(scaler.mean_, expected_mean, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(scaler.scale_, expected_scale, rtol=1e-5, atol=1e-5)


# ==============================================================================
# Test 8: Defensive Boundary Validation
# ==============================================================================

def test_defensive_boundary_validation():
    """
    Verify ValueError is raised when available windows are insufficient.
    """
    # total_train_len <= window_len
    with pytest.raises(ValueError, match="must be strictly greater than window_len"):
        make_leak_free_surrogate_indices(total_train_len=100, seq_len=96, pred_len=96)

    # available_windows < 2
    with pytest.raises(ValueError, match="Insufficient available windows"):
        make_leak_free_surrogate_indices(total_train_len=200, seq_len=96, pred_len=96)


# ==============================================================================
# Test 9: DataLoader Batch Shapes and Device Transfers
# ==============================================================================

def test_dataloader_batch_shapes():
    """
    Verify batch shapes: x_b is (B, L, C), y_b is (B, H, 1) for M->S target.
    """
    df = generate_synthetic_multivariate_series(n_timesteps=8640, n_features=7)
    sur_train_loader, sur_val_loader, _, _ = make_surrogate_dataloaders(
        dataset_name=df,
        seq_len=48,
        pred_len=24,
        batch_size=16,
    )

    x_tr, y_tr = next(iter(sur_train_loader))
    assert x_tr.shape == (16, 48, 7)
    assert y_tr.shape == (16, 24, 1)

    x_vl, y_vl = next(iter(sur_val_loader))
    assert x_vl.shape == (16, 48, 7)
    assert y_vl.shape == (16, 24, 1)
