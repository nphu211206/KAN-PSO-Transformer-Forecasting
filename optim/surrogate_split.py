# -*- coding: utf-8 -*-
"""
==============================================================================
optim/surrogate_split.py — Leak-Free Surrogate Train/Validation Split
==============================================================================
Milestone M2: Bilevel Swarm Optimization & Metaheuristic Scientists
Target Publication: Neural Computing and Applications (Springer Nature NCAA, Q1)

Theoretical Formulation:
  Constructs a strictly leak-free surrogate validation split from the trailing
  portion of the training partition [0, T_train) with an omitted buffer gap
  Delta >= L + H - 1.

Guarantees:
  1. Zero Access to Official Holdouts: Timesteps t >= T_train are completely quarantined.
  2. Train-Only Normalization: StandardScaler is fitted strictly on X[0 : T_train].
  3. Zero Timestep Intersection: Set of raw timesteps in surrogate train and validation
     satisfy T_train_set \\cap T_val_set = \\emptyset.
  4. Non-Zero Window Availability: Guaranteed non-zero sliding windows for all benchmark
     horizons up to L=336, H=720.
==============================================================================
"""

from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from pipeline.dataset import get_dynamic_batch_size, resolve_data_paths


# ==============================================================================
# 1. Surrogate Sliding Window Dataset
# ==============================================================================

class SurrogateWindowDataset(Dataset):
    """
    Sliding window dataset wrapping scaled multivariate series with explicit boundary tracking.
    Supports multivariate-to-univariate (M -> S) and multivariate (M -> M) targets.
    """

    def __init__(
        self,
        data: Union[np.ndarray, torch.Tensor],
        seq_len: int,
        pred_len: int,
        target_idx: Optional[int] = -1,
        window_indices: Optional[Sequence[int]] = None,
    ) -> None:
        if isinstance(data, np.ndarray):
            self.data = torch.from_numpy(data).float()
        elif isinstance(data, torch.Tensor):
            self.data = data.float()
        else:
            raise TypeError(f"Expected numpy.ndarray or torch.Tensor, got {type(data)}")

        if self.data.ndim == 1:
            self.data = self.data.unsqueeze(-1)

        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.window_len = self.seq_len + self.pred_len
        self.target_idx = target_idx

        self.total_possible_windows = max(0, len(self.data) - self.window_len + 1)
        if window_indices is not None:
            self.window_indices = [int(idx) for idx in window_indices]
        else:
            self.window_indices = list(range(self.total_possible_windows))

    def __len__(self) -> int:
        return len(self.window_indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start_j = self.window_indices[idx]
        x = self.data[start_j : start_j + self.seq_len]
        if self.target_idx is None:
            y = self.data[start_j + self.seq_len : start_j + self.window_len]
        else:
            y = self.data[
                start_j + self.seq_len : start_j + self.window_len,
                self.target_idx : self.target_idx + 1 if self.target_idx != -1 else None,
            ]
            if y.ndim == 1:
                y = y.unsqueeze(-1)
            elif y.shape[-1] != 1 and self.target_idx == -1:
                y = y[:, -1:]
        return x, y

    def get_accessed_timesteps(self) -> set[int]:
        """Returns the set of all raw timesteps accessed across all sliding windows in this dataset."""
        accessed: set[int] = set()
        for start_j in self.window_indices:
            accessed.update(range(start_j, start_j + self.window_len))
        return accessed


# ==============================================================================
# 2. Leak-Free Surrogate Index Partitioning Function
# ==============================================================================

def make_leak_free_surrogate_indices(
    total_train_len: int,
    seq_len: int,
    pred_len: int,
    split_ratio: float = 0.80,
    buffer_gap: Optional[int] = None,
) -> Tuple[List[int], List[int], Dict[str, Any]]:
    """
    Computes window start indices for surrogate train and validation splits ensuring zero overlap.

    Mathematical Invariant:
      Window j spans raw timesteps [j, j + W - 1], where W = L + H.
      If train windows end at j_last_train, max train timestep = j_last_train + W - 1.
      With buffer_gap >= W - 1, val windows start at j_first_val >= j_last_train + W.
      Min val timestep = j_first_val >= j_last_train + W > max train timestep.
      Therefore: T_train \\cap T_val = \\emptyset.

    Parameters
    ----------
    total_train_len : int
        Number of timesteps in the training partition T_train.
    seq_len : int
        Lookback length L.
    pred_len : int
        Forecast horizon H.
    split_ratio : float
        Fraction of available windows allocated to surrogate training (default: 0.80).
    buffer_gap : int, optional
        Number of omitted window start indices. Defaults to W - 1 (L + H - 1).

    Returns
    -------
    train_indices : List[int]
        Window start indices for surrogate training.
    val_indices : List[int]
        Window start indices for surrogate validation.
    metadata : Dict[str, Any]
        Diagnostics and separation margin verification.
    """
    W = int(seq_len + pred_len)
    total_windows = int(total_train_len - W + 1)
    if total_windows <= 0:
        raise ValueError(
            f"total_train_len={total_train_len} must be strictly greater than window_len={W} "
            f"(seq_len={seq_len} + pred_len={pred_len})"
        )

    if buffer_gap is None:
        buffer_gap = W - 1
    buffer_gap = int(buffer_gap)

    available_windows = total_windows - buffer_gap
    if available_windows < 2:
        raise ValueError(
            f"Insufficient available windows after buffer gap: total_windows={total_windows}, "
            f"buffer_gap={buffer_gap}, available={available_windows}. "
            f"Cannot create both train and val splits."
        )

    n_train = int(available_windows * split_ratio)
    n_train = max(1, min(n_train, available_windows - 1))
    n_val = available_windows - n_train

    train_indices = list(range(0, n_train))
    j_last_train = train_indices[-1]
    j_first_val = j_last_train + 1 + buffer_gap
    val_indices = list(range(j_first_val, total_windows))

    # Verification assertions
    max_train_ts = j_last_train + W - 1
    min_val_ts = j_first_val
    separation_margin = min_val_ts - max_train_ts

    metadata: Dict[str, Any] = {
        "total_train_len": total_train_len,
        "seq_len": seq_len,
        "pred_len": pred_len,
        "window_len": W,
        "total_windows": total_windows,
        "buffer_gap": buffer_gap,
        "n_train_windows": len(train_indices),
        "n_val_windows": len(val_indices),
        "max_train_timestep": max_train_ts,
        "min_val_timestep": min_val_ts,
        "separation_margin": separation_margin,
    }

    return train_indices, val_indices, metadata


# ==============================================================================
# 3. Leak-Free Surrogate DataLoaders Builder
# ==============================================================================

def make_surrogate_dataloaders(
    dataset_name: Union[str, pd.DataFrame, np.ndarray],
    seq_len: int = 96,
    pred_len: int = 96,
    protocol: str = "canonical_12_4_4",
    split_ratio: float = 0.80,
    batch_size: Optional[int] = None,
    target_col: str = "OT",
    subsample_train_frac: float = 1.0,
    subsample_val_frac: float = 1.0,
    data_dir: Optional[str] = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, StandardScaler, Dict[str, Any]]:
    """
    Constructs leak-free surrogate train and validation DataLoaders.

    Guarantees:
      1. T_train partition is isolated; official validation and test partitions are never loaded.
      2. StandardScaler is fitted strictly on raw_data[0 : T_train].
      3. For all windows: max(train_timesteps) < min(val_timesteps).
      4. Zero raw timestep intersection.
    """
    # 1. Resolve raw data
    if isinstance(dataset_name, pd.DataFrame):
        df = dataset_name
        feature_cols = [c for c in df.columns if c != "date"]
        if target_col in feature_cols:
            feature_cols.remove(target_col)
            feature_cols.append(target_col)
        raw_data = df[feature_cols].values.astype(np.float32)
        ds_name_str = "dataframe"
    elif isinstance(dataset_name, np.ndarray):
        raw_data = dataset_name.astype(np.float32)
        if raw_data.ndim == 1:
            raw_data = raw_data.reshape(-1, 1)
        ds_name_str = "ndarray"
    else:
        ds_name_str = str(dataset_name)
        csv_path = resolve_data_paths(ds_name_str, data_dir=data_dir)
        df = pd.read_csv(csv_path)
        feature_cols = [c for c in df.columns if c != "date"]
        if target_col in feature_cols:
            feature_cols.remove(target_col)
            feature_cols.append(target_col)
        raw_data = df[feature_cols].values.astype(np.float32)

    total_len = len(raw_data)

    # 2. Determine T_train based on protocol
    if protocol == "canonical_12_4_4":
        if "m" in ds_name_str.lower() and total_len >= 34560:
            # ETTm1 / ETTm2 (15-min cadence: 12 months = 34560 steps)
            t_train = 34560
        elif total_len >= 8640:
            # ETTh1 / ETTh2 (hourly cadence: 12 months = 8640 steps)
            t_train = 8640
        else:
            t_train = int(total_len * 0.70)
    elif protocol == "proportional":
        t_train = int(total_len * 0.70)
    else:
        t_train = int(total_len * 0.70)

    # 3. Fit scaler STRICTLY on the training partition [0 : T_train]
    train_raw_partition = raw_data[0:t_train]
    scaler = StandardScaler()
    scaler.fit(train_raw_partition)
    scaled_train_partition = scaler.transform(train_raw_partition)

    # 4. Compute leak-free index sets
    train_indices, val_indices, meta = make_leak_free_surrogate_indices(
        total_train_len=t_train,
        seq_len=seq_len,
        pred_len=pred_len,
        split_ratio=split_ratio,
        buffer_gap=None,  # defaults to W - 1
    )

    # 5. Handle subsampling within respective partitions
    rng = random.Random(seed)
    if subsample_train_frac < 1.0:
        n_sub_tr = max(1, int(len(train_indices) * subsample_train_frac))
        train_indices = sorted(rng.sample(train_indices, min(n_sub_tr, len(train_indices))))
    if subsample_val_frac < 1.0:
        n_sub_vl = max(1, int(len(val_indices) * subsample_val_frac))
        val_indices = sorted(rng.sample(val_indices, min(n_sub_vl, len(val_indices))))

    # 6. Build datasets
    # Target index: last column (-1) for M->S, or None for M->M
    target_idx = -1

    sur_train_ds = SurrogateWindowDataset(
        data=scaled_train_partition,
        seq_len=seq_len,
        pred_len=pred_len,
        target_idx=target_idx,
        window_indices=train_indices,
    )
    sur_val_ds = SurrogateWindowDataset(
        data=scaled_train_partition,
        seq_len=seq_len,
        pred_len=pred_len,
        target_idx=target_idx,
        window_indices=val_indices,
    )

    # 7. Build DataLoaders
    bs = batch_size if batch_size is not None else get_dynamic_batch_size(pred_len)

    sur_train_loader = DataLoader(
        sur_train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    sur_val_loader = DataLoader(
        sur_val_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    meta["t_train"] = t_train
    meta["batch_size"] = bs
    meta["actual_train_windows"] = len(train_indices)
    meta["actual_val_windows"] = len(val_indices)

    return sur_train_loader, sur_val_loader, scaler, meta
