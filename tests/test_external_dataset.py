# -*- coding: utf-8 -*-
"""
tests/test_external_dataset.py — Unit and integration tests for dataset pipeline.

Tests:
1. Canonical 12/4/4 partitioning for ETTh (hourly) and ETTm (15-min, 4x counts).
2. Leak-free train-only StandardScaler fitting across all splits.
3. Forecasting mode contracts: M -> S, S -> S, and M -> M.
4. IEEE Std C57.91-2011 substation telemetry generator and external dataset loader.
5. Target unscaling utility (inverse_transform_target) on numpy and torch tensors.
6. Dynamic batch sizing policy.
"""

from __future__ import annotations

import os
import tempfile
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from pipeline.dataset import (
    DATA_URLS,
    SlidingWindowDataset,
    build_dataloaders,
    compute_sample_metrics_ddof1,
    generate_ieee_c5791_substation_telemetry,
    get_dataloader,
    get_dynamic_batch_size,
    inverse_transform_target,
    resolve_data_paths,
)


class TestDatasetSplitsAndScaling:
    """Tests for chronological dataset partitioning and leak-free scaling."""

    def test_canonical_hourly_etth1_partitioning(self):
        """Verify ETTh1 canonical 12/4/4 month splits (8640 / 2880 / 2880)."""
        train_l, val_l, test_l, scaler = get_dataloader(
            dataset_name="ETTh1",
            seq_len=336,
            pred_len=96,
            features="MS",
            batch_size=32,
        )
        # Train slice has 8640 steps: W_train = 8640 - 336 - 96 + 1 = 8209
        assert len(train_l.dataset) == 8209
        # Val slice has 2880 steps + 336 lookback buffer: W_val = 2880 - 96 + 1 = 2785
        assert len(val_l.dataset) == 2785
        # Test slice has 2880 steps + 336 lookback buffer: W_test = 2880 - 96 + 1 = 2785
        assert len(test_l.dataset) == 2785

    def test_canonical_15min_ettm1_partitioning_4x(self):
        """Verify ETTm1 canonical 12/4/4 month splits scaled 4x (34560 / 11520 / 11520)."""
        train_l, val_l, test_l, scaler = get_dataloader(
            dataset_name="ETTm1",
            seq_len=336,
            pred_len=96,
            features="MS",
            batch_size=32,
        )
        # Train slice has 34560 steps: W_train = 34560 - 336 - 96 + 1 = 34129
        assert len(train_l.dataset) == 34129
        # Val slice has 11520 steps + 336 buffer: W_val = 11520 - 96 + 1 = 11425
        assert len(val_l.dataset) == 11425
        # Test slice has 11520 steps + 336 buffer: W_test = 11520 - 96 + 1 = 11425
        assert len(test_l.dataset) == 11425

    def test_train_only_scaler_leak_free(self):
        """Verify StandardScaler is strictly fitted on training slice, not val/test."""
        filepath = resolve_data_paths("ETTh1")
        df = pd.read_csv(filepath)
        cols = [c for c in df.columns if c != "date"]
        if "OT" in cols:
            cols.remove("OT")
            cols.append("OT")

        train_data = df[cols].values[:8640].astype(np.float32)
        ref_scaler = StandardScaler().fit(train_data)

        train_l, val_l, test_l, scaler = get_dataloader(
            dataset_name="ETTh1",
            seq_len=96,
            pred_len=96,
            features="MS",
        )

        np.testing.assert_allclose(scaler.mean_, ref_scaler.mean_, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(scaler.scale_, ref_scaler.scale_, rtol=1e-5, atol=1e-5)


class TestForecastingModes:
    """Tests for M->S, S->S, and M->M input/target tensor shapes."""

    def test_multivariate_to_univariate_ms_mode(self):
        """Verify features='MS' produces (B, L, 7) inputs and (B, H, 1) target."""
        train_l, _, _, _ = get_dataloader(
            dataset_name="ETTh1",
            seq_len=96,
            pred_len=48,
            features="MS",
            batch_size=16,
        )
        xb, yb = next(iter(train_l))
        assert xb.shape == (16, 96, 7)
        assert yb.shape == (16, 48, 1)

    def test_univariate_s_mode(self):
        """Verify features='S' produces (B, L, 1) inputs and (B, H, 1) target."""
        train_l, _, _, _ = get_dataloader(
            dataset_name="ETTh1",
            seq_len=96,
            pred_len=48,
            features="S",
            batch_size=16,
        )
        xb, yb = next(iter(train_l))
        assert xb.shape == (16, 96, 1)
        assert yb.shape == (16, 48, 1)

    def test_multivariate_m_mode(self):
        """Verify features='M' produces (B, L, 7) inputs and (B, H, 7) target."""
        train_l, _, _, _ = build_dataloaders(
            dataset_name="ETTh1",
            seq_len=96,
            pred_len=48,
            features="M",
            batch_size=16,
        )
        xb, yb = next(iter(train_l))
        assert xb.shape == (16, 96, 7)
        assert yb.shape == (16, 48, 7)


class TestExternalTransformerTelemetry:
    """Tests for external IEEE C57.91 substation telemetry generation and loading."""

    def test_ieee_c5791_generator_schema_and_physics(self):
        """Verify generated telemetry adheres to IEEE Std C57.91-2011 schema and physical bounds."""
        df = generate_ieee_c5791_substation_telemetry(n_hours=1000, seed=2024)
        expected_cols = [
            "date",
            "ambient_temperature",
            "active_power",
            "reactive_power",
            "current_load",
            "voltage",
            "relative_humidity",
            "OT",
        ]
        assert list(df.columns) == expected_cols
        assert len(df) == 1000

        # Physical reasonableness checks
        assert -10.0 <= df["ambient_temperature"].min()
        assert df["ambient_temperature"].max() <= 50.0
        assert 20.0 <= df["OT"].mean() <= 85.0
        assert df["relative_humidity"].min() >= 10.0
        assert df["relative_humidity"].max() <= 100.0

    def test_ieee_c5791_generator_deterministic_seeding(self):
        """Verify deterministic generation with identical random seed."""
        df1 = generate_ieee_c5791_substation_telemetry(n_hours=500, seed=2026)
        df2 = generate_ieee_c5791_substation_telemetry(n_hours=500, seed=2026)
        pd.testing.assert_frame_equal(df1, df2)

    def test_external_transformer_dataloader_integration(self):
        """Verify get_dataloader transparently handles external_transformer dataset."""
        train_l, val_l, test_l, scaler = get_dataloader(
            dataset_name="external_transformer",
            seq_len=96,
            pred_len=48,
            features="MS",
            batch_size=16,
        )
        xb, yb = next(iter(train_l))
        assert xb.shape == (16, 96, 7)
        assert yb.shape == (16, 48, 1)
        assert len(train_l) > 0
        assert len(val_l) > 0
        assert len(test_l) > 0


class TestUtilitiesAndEdgeCases:
    """Tests for target unscaling, sample statistics with ddof=1, and dynamic batch size."""

    def test_inverse_transform_target_numpy_and_tensor(self):
        """Verify target inversion correctly rescales predictions to original deg C."""
        scaler = StandardScaler()
        # Mock 7 features with mean and scale
        data = np.array([[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 45.0],
                         [12.0, 22.0, 32.0, 42.0, 52.0, 62.0, 55.0]], dtype=np.float32)
        scaler.fit(data)

        # OT is target at index -1: mean=50.0, std=5.0
        y_scaled_np = np.array([[[0.0]], [[1.0]], [[-1.0]]], dtype=np.float32)
        y_orig_np = inverse_transform_target(scaler, y_scaled_np, target_idx=-1)
        np.testing.assert_allclose(y_orig_np, np.array([[[50.0]], [[55.0]], [[45.0]]]), atol=1e-4)

        y_scaled_torch = torch.tensor([[[0.0]], [[2.0]]], dtype=torch.float32)
        y_orig_torch = inverse_transform_target(scaler, y_scaled_torch, target_idx=-1)
        assert isinstance(y_orig_torch, torch.Tensor)
        assert torch.allclose(y_orig_torch, torch.tensor([[[50.0]], [[60.0]]]), atol=1e-4)

    def test_dynamic_batch_sizing(self):
        """Verify batch sizing policy: 128 for H <= 192, 32 for H >= 336."""
        assert get_dynamic_batch_size(96) == 128
        assert get_dynamic_batch_size(192) == 128
        assert get_dynamic_batch_size(336) == 32
        assert get_dynamic_batch_size(720) == 32

    def test_sample_metrics_ddof1(self):
        """Verify Bessel's correction ddof=1 on sample mean and standard deviation."""
        errors = [0.1, 0.2, 0.3, 0.4, 0.5]
        mean_val, std_val = compute_sample_metrics_ddof1(errors)
        assert abs(mean_val - 0.3) < 1e-6
        assert abs(std_val - np.std(errors, ddof=1)) < 1e-6

        # Single element edge case
        m1, s1 = compute_sample_metrics_ddof1([0.5])
        assert m1 == 0.5
        assert np.isnan(s1)
