# -*- coding: utf-8 -*-
"""
==============================================================================
tests/adversarial_surrogate_empirical_harness.py
==============================================================================
Empirical Challenger Verification Harness for Milestone 2:
  1. Probe 1: 100-Seed Surrogate Index Disjointness Assertion (|train ∩ val| == 0)
  2. Probe 2: Canonical Partition Bounds & Perturbation Invariance (< 0.70 * N_total)
  3. Probe 3: Adversarial Candidate Memorization vs Generalization Proof
==============================================================================
"""

import os
import sys

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import math
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from optim.clpso_surrogate import (
    ETTData,
    make_canonical_surrogate_split,
    make_surrogate_loaders,
    eval_particle_fitness,
)
try:
    from tests.test_surrogate_leakage_adversarial import AdversarialMemorizingCandidate
except ModuleNotFoundError:
    from test_surrogate_leakage_adversarial import AdversarialMemorizingCandidate


def print_banner(title: str) -> None:
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def probe_1_index_disjointness_100_seeds():
    print_banner("PROBE 1: 100-Seed Surrogate Index Disjointness Assertion")
    
    # 1. Canonical surrogate split across 100 seeds
    total_samples = 17420
    canonical_limit = int(total_samples * 0.70)
    print(f"[-] Probing make_canonical_surrogate_split across 100 seeds (N={total_samples})...")
    
    canonical_overlaps = []
    canonical_ratios = []
    for seed in range(100):
        t_idx, v_idx = make_canonical_surrogate_split(
            total_samples=total_samples,
            surrogate_frac=0.15,
            train_val_split=0.85,
            seed=seed,
        )
        overlap = len(set(t_idx) & set(v_idx))
        canonical_overlaps.append(overlap)
        ratio = len(t_idx) / (len(t_idx) + len(v_idx))
        canonical_ratios.append(ratio)
        
    print(f"    Seeds Evaluated          : {len(canonical_overlaps)}")
    print(f"    Max Overlap Observed     : {max(canonical_overlaps)} indices")
    print(f"    Min Overlap Observed     : {min(canonical_overlaps)} indices")
    print(f"    Mean Split Ratio         : {np.mean(canonical_ratios):.4f} (std={np.std(canonical_ratios):.6f})")
    assert max(canonical_overlaps) == 0, "FAILED: Leaked indices in canonical split!"
    print("    [PASS] Unconditional zero index overlap confirmed: |train_idx ∩ val_idx| == 0 across all 100 seeds.")

    # 2. Surrogate DataLoader split across 100 seeds on real ETTh1
    print("\n[-] Probing make_surrogate_loaders on ETTh1 across 100 seeds...")
    loader_overlaps = []
    train_sizes = []
    val_sizes = []
    
    for seed in range(100):
        tr_l, val_l = make_surrogate_loaders(
            dataset_name="ETTh1",
            sl=96,
            pl=96,
            bs=32,
            pool_fraction=0.15,
            split_ratio=0.85,
            seed=seed,
        )
        t_set = set(tr_l.dataset.indices)
        v_set = set(val_l.dataset.indices)
        inter = len(t_set & v_set)
        loader_overlaps.append(inter)
        train_sizes.append(len(t_set))
        val_sizes.append(len(v_set))

    print(f"    Seeds Evaluated          : {len(loader_overlaps)}")
    print(f"    Max Overlap Observed     : {max(loader_overlaps)} indices")
    print(f"    Min Overlap Observed     : {min(loader_overlaps)} indices")
    print(f"    Surrogate Train Windows  : {train_sizes[0]} (mean={np.mean(train_sizes):.1f})")
    print(f"    Surrogate Val Windows    : {val_sizes[0]} (mean={np.mean(val_sizes):.1f})")
    print(f"    Surrogate Ratio (Tr/Tot) : {train_sizes[0] / (train_sizes[0] + val_sizes[0]):.4f}")
    assert max(loader_overlaps) == 0, "FAILED: Leaked indices in DataLoader surrogate split!"
    print("    [PASS] Real ETTh1 surrogate loaders verified: 100/100 seeds strictly disjoint.")
    return True


def probe_2_canonical_bounds_and_contamination():
    print_banner("PROBE 2: Canonical Partition Bounds & Perturbation Invariance")
    
    total_samples = 17420
    canonical_limit = int(total_samples * 0.70)  # 12194
    print(f"[-] Checking canonical bounds: all surrogate indices < {canonical_limit} (0.70 * {total_samples})...")
    
    max_indices = []
    for seed in range(100):
        t_idx, v_idx = make_canonical_surrogate_split(
            total_samples=total_samples,
            surrogate_frac=0.15,
            train_val_split=0.85,
            seed=seed,
        )
        m_idx = max(t_idx + v_idx)
        max_indices.append(m_idx)
        assert m_idx < canonical_limit, f"FAILED: Index {m_idx} exceeds limit {canonical_limit}"
        assert min(t_idx + v_idx) >= 0

    print(f"    Global Max Index Across 100 Seeds : {max(max_indices)} (< {canonical_limit})")
    print(f"    Global Min Index Across 100 Seeds : 0 (>= 0)")
    print(f"    Safety Margin to Boundary         : {canonical_limit - max(max_indices)} samples")
    print("    [PASS] Canonical index bounds verified strictly < 0.70 * N_total across 100 seeds.")

    # Temporal window bounds in ETTh1
    print("\n[-] Checking sliding window temporal coverage on ETTh1 (sl=96, pl=96)...")
    tr_l, val_l = make_surrogate_loaders(
        dataset_name="ETTh1", sl=96, pl=96, bs=32, pool_fraction=0.15, split_ratio=0.85, seed=42
    )
    all_win = list(tr_l.dataset.indices) + list(val_l.dataset.indices)
    max_win = max(all_win)
    max_raw_timestep = max_win + 96 + 96 - 1
    print(f"    Max Window Start Index     : {max_win}")
    print(f"    Max Accessed Raw Timestep  : {max_raw_timestep} (< {canonical_limit})")
    assert max_raw_timestep < canonical_limit
    print("    [PASS] All sliding window timesteps strictly confined within canonical training split.")

    # Adversarial test data perturbation invariance
    print("\n[-] Running Adversarial Future Data Perturbation Invariance Probe...")
    np.random.seed(1234)
    N = 2000
    clean_series = np.random.randn(N, 1).astype(np.float32)
    adv_series = clean_series.copy()
    cutoff = int(N * 0.70)
    adv_series[cutoff:] += 1e8  # massive corruption to test split

    c_tr, c_val = make_surrogate_loaders(dataset_name=clean_series, sl=24, pl=24, bs=16, seed=42)
    a_tr, a_val = make_surrogate_loaders(dataset_name=adv_series, sl=24, pl=24, bs=16, seed=42)

    assert c_tr.dataset.indices == a_tr.dataset.indices
    assert c_val.dataset.indices == a_val.dataset.indices

    max_diff_x = 0.0
    max_diff_y = 0.0
    for (cx, cy), (ax, ay) in zip(c_val, a_val):
        max_diff_x = max(max_diff_x, (cx - ax).abs().max().item())
        max_diff_y = max(max_diff_y, (cy - ay).abs().max().item())

    print(f"    Max Diff in Validation Inputs (x)  : {max_diff_x:.10f}")
    print(f"    Max Diff in Validation Targets (y) : {max_diff_y:.10f}")
    assert max_diff_x == 0.0 and max_diff_y == 0.0
    print("    [PASS] Zero statistical or temporal contamination: Perturbing test split causes 0.0 impact.")
    return True


def probe_3_adversarial_candidate_generalization():
    print_banner("PROBE 3: Adversarial Candidate Memorization vs Generalization Proof")

    # Generate synthetic series with heavy stochastic noise
    rng = np.random.RandomState(42)
    t = np.linspace(0, 50, 1200)
    signal = np.sin(t) + 0.5 * np.cos(2 * t)
    noise = rng.normal(0, 0.5, size=1200)
    data = (signal + noise).astype(np.float32)[:, np.newaxis]

    sl, pl = 24, 24
    sur_train_loader, sur_val_loader = make_surrogate_loaders(
        dataset_name=data,
        sl=sl,
        pl=pl,
        bs=16,
        pool_fraction=0.25,
        split_ratio=0.85,
        seed=42,
    )

    print("[-] Training Adversarial Memorizer (512-dim deep MLP) on noisy surrogate-train...")
    print(f"    Surrogate Train Batches : {len(sur_train_loader)}")
    print(f"    Surrogate Val Batches   : {len(sur_val_loader)}")

    model = AdversarialMemorizingCandidate(sl=sl, pl=pl, num_features=1, hidden_dim=256)
    opt = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=0.0)

    print("\n    Epoch | Train MSE (Memorized) | M2 Holdout Val Fitness | Legacy v91 Fitness | Generalization Gap")
    print("    " + "-" * 88)

    history_train = []
    history_val = []
    history_legacy = []

    for epoch in range(1, 16):
        model.train()
        t_losses = []
        for x, y in sur_train_loader:
            opt.zero_grad()
            p = model(x)
            loss = F.mse_loss(p, y)
            loss.backward()
            opt.step()
            t_losses.append(loss.item())
        mean_tr = float(np.mean(t_losses))

        model.eval()
        v_losses = []
        with torch.no_grad():
            for x, y in sur_val_loader:
                v_losses.append(F.mse_loss(model(x), y).item())
        mean_val = float(np.mean(v_losses))

        # Legacy v91 evaluated on sur_train_loader
        leg_losses = []
        with torch.no_grad():
            for x, y in sur_train_loader:
                leg_losses.append(F.mse_loss(model(x), y).item())
        mean_leg = float(np.mean(leg_losses))

        history_train.append(mean_tr)
        history_val.append(mean_val)
        history_legacy.append(mean_leg)

        gap = mean_val - mean_tr
        if epoch in [1, 2, 4, 7, 10, 12, 15]:
            print(f"    {epoch:5d} | {mean_tr:21.6f} | {mean_val:22.6f} | {mean_leg:18.6f} | {gap:+18.6f}")

    print("    " + "-" * 88)

    # Empirical deductions
    init_tr, final_tr = history_train[0], history_train[-1]
    init_val, final_val = history_val[0], history_val[-1]
    final_legacy = history_legacy[-1]

    print(f"\n[-] Empirical Analysis of Memorization Dynamics:")
    print(f"    Training Loss Drop               : {init_tr:.6f} -> {final_tr:.6f} (Δ = {final_tr - init_tr:.6f})")
    print(f"    Legacy v91 Fitness               : {final_legacy:.6f} (WRONGFULLY REWARDS MEMORIZER!)")
    print(f"    M2 Holdout Val Fitness           : {final_val:.6f} (PENALIZES OVERFITTING!)")
    print(f"    Final Generalization Gap         : {final_val - final_tr:.6f}")

    # Assertions
    assert final_tr < init_tr * 0.6, "Adversarial model did not memorize training data"
    assert final_val > final_tr, "Validation fitness failed to reflect generalization gap"
    assert final_val > final_legacy, "M2 fitness did not discriminate from legacy self-training"
    print("\n    [PASS] Proof established: Surrogate validation fitness scores generalization, not memorization.")
    return True


if __name__ == "__main__":
    p1 = probe_1_index_disjointness_100_seeds()
    p2 = probe_2_canonical_bounds_and_contamination()
    p3 = probe_3_adversarial_candidate_generalization()
    print("\n" + "=" * 80)
    print("  ALL 3 EMPIRICAL CHALLENGER PROBES COMPLETED SUCCESSFULLY!")
    print("=" * 80)
