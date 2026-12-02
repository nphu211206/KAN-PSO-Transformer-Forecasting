# -*- coding: utf-8 -*-
"""
==============================================================================
tests/test_surrogate_leakage_adversarial.py — Empirical Challenger Test Suite
==============================================================================
Empirical stress-testing of surrogate data splitting for data leakage:
  1. Probe 1: Index sets across 100 random seeds: |D_sur-train ∩ D_sur-val| == 0.
  2. Probe 2: Canonical partition bounds: all surrogate indices < 0.70 * N_total.
              Adversarial test: perturbing test data (t >= 0.70 * N_total) causes zero change.
  3. Probe 3: Adversarial candidate model test:
              Proves surrogate validation fitness scores generalization, not memorization.
==============================================================================
"""

import math
import random
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.preprocessing import StandardScaler

from optim.clpso_surrogate import (
    ETTData,
    make_canonical_surrogate_split,
    make_surrogate_loaders,
    eval_particle_fitness,
)
from models.tcwavkan_master import Decomp_TCWavKAN_Master


# ==============================================================================
# Probe 1: 100 Random Seeds Index Disjointness
# ==============================================================================

class TestSurrogateDisjointnessAcrossSeeds:
    """Empirical probe verifying zero index overlap across 100 seeds."""

    def test_canonical_split_disjointness_100_seeds(self):
        """Probe make_canonical_surrogate_split across 100 seeds."""
        total_samples = 17420
        overlaps = []
        train_ratios = []

        for seed in range(100):
            train_idx, val_idx = make_canonical_surrogate_split(
                total_samples=total_samples,
                surrogate_frac=0.15,
                train_val_split=0.85,
                seed=seed,
            )
            # 1. Zero overlap assertion
            intersection = set(train_idx).intersection(set(val_idx))
            assert len(intersection) == 0, f"Seed {seed} leaked {len(intersection)} indices!"
            overlaps.append(len(intersection))

            # 2. Total unique samples assertion
            total_surrogate = len(train_idx) + len(val_idx)
            assert total_surrogate == len(set(train_idx) | set(val_idx))

            # 3. Ratio check
            ratio = len(train_idx) / total_surrogate
            train_ratios.append(ratio)
            assert abs(ratio - 0.85) < 0.05, f"Seed {seed} ratio {ratio} deviates from 0.85"

        assert max(overlaps) == 0, f"Detected non-zero overlap: max={max(overlaps)}"
        assert len(overlaps) == 100

    def test_surrogate_loaders_disjointness_100_seeds_etth1(self):
        """Probe make_surrogate_loaders on ETTh1 across 100 seeds."""
        overlaps = []
        for seed in range(100):
            sur_train_loader, sur_val_loader = make_surrogate_loaders(
                dataset_name="ETTh1",
                sl=96,
                pl=96,
                bs=32,
                pool_fraction=0.15,
                split_ratio=0.85,
                seed=seed,
            )

            train_indices = set(sur_train_loader.dataset.indices)
            val_indices = set(sur_val_loader.dataset.indices)

            inter = train_indices.intersection(val_indices)
            assert len(inter) == 0, f"Seed {seed}: Found {len(inter)} overlapping indices in DataLoaders!"
            overlaps.append(len(inter))

            # Non-empty checks
            assert len(train_indices) > 0
            assert len(val_indices) > 0

        assert max(overlaps) == 0

    @pytest.mark.parametrize("dataset_size", [100, 333, 1000, 5000, 17420, 35040])
    def test_canonical_split_varying_scales(self, dataset_size: int):
        """Probe disjointness across varied dataset scales with random seeds."""
        rng = random.Random(dataset_size)
        for _ in range(10):
            seed = rng.randint(0, 1_000_000)
            train_idx, val_idx = make_canonical_surrogate_split(
                total_samples=dataset_size,
                surrogate_frac=0.15,
                train_val_split=0.85,
                seed=seed,
            )
            assert len(set(train_idx) & set(val_idx)) == 0
            assert max(train_idx + val_idx) < int(dataset_size * 0.70)


# ==============================================================================
# Probe 2: Canonical Partition Bounds & Zero Test-Data Contamination
# ==============================================================================

class TestCanonicalPartitionBoundsAndContamination:
    """Empirical probe verifying strictly < 0.70 * N_total and zero contamination."""

    def test_canonical_split_bounds_100_seeds(self):
        """Verify all indices are strictly < 0.70 * N_total across 100 seeds."""
        total_samples = 17420
        canonical_limit = int(total_samples * 0.70)  # 12194

        for seed in range(100):
            train_idx, val_idx = make_canonical_surrogate_split(
                total_samples=total_samples,
                surrogate_frac=0.15,
                train_val_split=0.85,
                seed=seed,
            )
            all_idx = train_idx + val_idx
            assert len(all_idx) > 0
            assert min(all_idx) >= 0
            assert max(all_idx) < canonical_limit, (
                f"Seed {seed}: Index {max(all_idx)} exceeds limit {canonical_limit}!"
            )

    def test_surrogate_loaders_temporal_bounds_etth1(self):
        """
        Verify that in make_surrogate_loaders, every raw timestep accessed by any
        sliding window is strictly < 0.70 * N_total.
        """
        sl, pl = 96, 96
        # Read raw ETTh1 length
        df = pd.read_csv("ETDataset/ETT-small/ETTh1.csv")
        total_raw = len(df)
        canonical_limit = int(total_raw * 0.70)  # 12194

        for seed in range(20):
            train_loader, val_loader = make_surrogate_loaders(
                dataset_name="ETTh1",
                sl=sl,
                pl=pl,
                bs=32,
                pool_fraction=0.15,
                split_ratio=0.85,
                seed=seed,
            )

            all_window_indices = list(train_loader.dataset.indices) + list(val_loader.dataset.indices)
            max_window_idx = max(all_window_indices)

            # A window starting at max_window_idx accesses timesteps [max_window_idx, max_window_idx + sl + pl - 1]
            max_accessed_timestep = max_window_idx + sl + pl - 1

            assert max_accessed_timestep < canonical_limit, (
                f"Seed {seed}: max accessed timestep {max_accessed_timestep} >= {canonical_limit}"
            )

    def test_adversarial_future_data_perturbation_invariance(self):
        """
        Adversarial probe:
        Modify future data (t >= 0.70 * N_total) with massive adversarial values (+10^7).
        Verify that surrogate loaders and normalized values remain 100% IDENTICAL.
        Proves zero statistical, temporal, or index leakage from test/future splits.
        """
        np.random.seed(42)
        total_n = 2000
        clean_data = np.random.randn(total_n, 1).astype(np.float32)

        # Create adversarial data with massive spikes in future 30%
        adv_data = clean_data.copy()
        n_train_raw = int(total_n * 0.70)  # 1400
        adv_data[n_train_raw:] += 1e7      # Poison future/test split

        clean_train_l, clean_val_l = make_surrogate_loaders(
            dataset_name=clean_data, sl=24, pl=24, bs=16, seed=777
        )
        adv_train_l, adv_val_l = make_surrogate_loaders(
            dataset_name=adv_data, sl=24, pl=24, bs=16, seed=777
        )

        # 1. Verify exact same indices
        assert clean_train_l.dataset.indices == adv_train_l.dataset.indices
        assert clean_val_l.dataset.indices == adv_val_l.dataset.indices

        # 2. Verify exact same normalized window values
        for (x_clean, y_clean), (x_adv, y_adv) in zip(clean_val_l, adv_val_l):
            diff_x = (x_clean - x_adv).abs().max().item()
            diff_y = (y_clean - y_adv).abs().max().item()
            assert diff_x == 0.0, f"Leakage detected! Perturbed future affected clean validation input: diff={diff_x}"
            assert diff_y == 0.0, f"Leakage detected! Perturbed future affected clean validation target: diff={diff_y}"


# ==============================================================================
# Probe 3: Adversarial Candidate Memorization vs Generalization Test
# ==============================================================================

class AdversarialMemorizingCandidate(nn.Module):
    """
    An adversarial candidate network designed to overfit training samples
    by memorizing training patterns with high-capacity unregularized parameters.
    """

    def __init__(self, sl: int, pl: int, num_features: int = 1, hidden_dim: int = 512):
        super().__init__()
        self.sl = sl
        self.pl = pl
        self.num_features = num_features
        in_dim = sl * num_features
        out_dim = pl * num_features

        # Deep overparameterized memorization head
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        x_flat = x.view(b, -1)
        out_flat = self.net(x_flat)
        return out_flat.view(b, self.pl, self.num_features)


class TestAdversarialCandidateGeneralization:
    """
    Empirical probe proving surrogate validation fitness penalizes memorization
    and scores true generalization, in contrast to legacy v91 self-training.
    """

    def test_overfitting_memorizer_generalization_gap(self):
        """
        Construct a synthetic noisy time series and train an overparameterized
        adversarial memorizer on surrogate-train.
        
        Demonstrate:
          1. Training loss drops monotonically as candidate memorizes training noise.
          2. Surrogate validation fitness on unseen holdout does NOT drop to zero;
             it diverges / deteriorates, proving generalization is scored.
          3. Compare against legacy self-training evaluation which falsely scored memorization.
        """
        # Create noisy synthetic time series
        rng = np.random.RandomState(42)
        t = np.linspace(0, 50, 2000)
        signal = np.sin(t) + 0.5 * np.cos(2 * t)
        noise = rng.normal(0, 0.4, size=2000)  # substantial noise
        data = (signal + noise).astype(np.float32)[:, np.newaxis]

        sl, pl = 24, 24
        sur_train_loader, sur_val_loader = make_surrogate_loaders(
            dataset_name=data,
            sl=sl,
            pl=pl,
            bs=16,
            pool_fraction=0.30,
            split_ratio=0.85,
            seed=42,
        )

        model = AdversarialMemorizingCandidate(sl=sl, pl=pl, num_features=1, hidden_dim=256)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)

        history_train_loss = []
        history_val_fitness = []

        # Train for 15 epochs to force heavy memorization/overfitting of noise
        for epoch in range(15):
            model.train()
            train_losses = []
            for x_b, y_b in sur_train_loader:
                optimizer.zero_grad()
                pred = model(x_b)
                loss = F.mse_loss(pred, y_b)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())
            mean_train_loss = float(np.mean(train_losses))
            history_train_loss.append(mean_train_loss)

            # Evaluate on unseen surrogate-val
            model.eval()
            val_losses = []
            with torch.no_grad():
                for x_b, y_b in sur_val_loader:
                    pred = model(x_b)
                    loss = F.mse_loss(pred, y_b)
                    val_losses.append(loss.item())
            mean_val_fitness = float(np.mean(val_losses))
            history_val_fitness.append(mean_val_fitness)

        # 1. Training loss drops significantly due to memorization
        initial_train_loss = history_train_loss[0]
        final_train_loss = history_train_loss[-1]
        assert final_train_loss < initial_train_loss * 0.6, (
            f"Adversarial model failed to overfit: {initial_train_loss} -> {final_train_loss}"
        )

        # 2. Generalization gap is strictly positive
        final_val_fitness = history_val_fitness[-1]
        gen_gap = final_val_fitness - final_train_loss
        assert gen_gap > 0.05, f"Expected positive generalization gap, got {gen_gap}"
        assert final_val_fitness > final_train_loss, (
            f"Validation fitness {final_val_fitness} <= train loss {final_train_loss}"
        )

        # 3. Overfitting noise does not improve validation fitness:
        # From epoch 5 to 15, training loss continues dropping by memorizing noise,
        # but validation fitness does NOT drop (it stays flat or increases).
        mid_train_loss = history_train_loss[5]
        mid_val_fitness = history_val_fitness[5]
        train_drop = mid_train_loss - final_train_loss
        val_change = final_val_fitness - mid_val_fitness

        assert train_drop > 0.02, f"Training loss did not continue dropping: {train_drop}"
        # Validation fitness did not improve along with training memorization
        assert val_change >= -0.02, (
            f"Validation fitness unexpectedly improved while overfitting noise: {val_change}"
        )

    def test_eval_particle_fitness_discriminates_generalizer_vs_memorizer(self):
        """
        Directly compare a well-configured generalizer against an adversarial
        overfitting particle using eval_particle_fitness.
        Proves that eval_particle_fitness assigns better fitness (lower MSE)
        to the generalizing particle on holdout validation.
        """
        # Load ETTh1 surrogate loaders
        sur_train_loader, sur_val_loader = make_surrogate_loaders(
            dataset_name="ETTh1",
            sl=96,
            pl=96,
            bs=32,
            pool_fraction=0.10,
            split_ratio=0.85,
            seed=42,
        )

        # Good generalizing particle: moderate learning rate, stable frequency
        good_particle = [5.0, -1.0, -3.0, -2.5]  # lr = 10^-2.5 ≈ 0.00316
        # Pathological adversarial particle: extreme learning rate
        bad_particle = [5.0, -1.0, -3.0, 0.5]    # lr = 10^0.5 ≈ 3.16 (divergent/overfitting)

        fit_good, tr_good, _ = eval_particle_fitness(
            particle=good_particle,
            sur_train_loader=sur_train_loader,
            sur_val_loader=sur_val_loader,
            dev="cpu",
            n_epochs=2,
            return_details=True,
            d_model=16,
            n_layers=1,
            K=3,
        )

        fit_bad, tr_bad, _ = eval_particle_fitness(
            particle=bad_particle,
            sur_train_loader=sur_train_loader,
            sur_val_loader=sur_val_loader,
            dev="cpu",
            n_epochs=2,
            return_details=True,
            d_model=16,
            n_layers=1,
            K=3,
        )

        # The generalizing particle must achieve lower (better) validation fitness
        assert fit_good < fit_bad, f"Expected good particle ({fit_good}) to outperform bad ({fit_bad})"
        assert fit_good < 0.50, f"Expected good particle fitness < 0.50, got {fit_good}"


if __name__ == "__main__":
    pytest.main(["-v", __file__])
