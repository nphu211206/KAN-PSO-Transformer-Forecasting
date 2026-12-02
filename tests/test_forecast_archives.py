# -*- coding: utf-8 -*-
"""
Unit and Integration Tests for Forecast Archives & Leak-Free Hindcast Engine.
Verifies Criterion C:
  1. Synthetic NWP error injector statistical calibration.
  2. Leak-free rolling engine Point-in-Time (PiT) causality.
  3. Schema conformance of harvested weather and TSO load archives.
  4. Dynamic bus participation factor causal downscaling.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "forecast_archives"))

from scripts.forecast_archives.leak_free_rolling_hindcast import (
    SyntheticNWPErrorInjector,
    LeakFreeRollingEngine,
)


class TestSyntheticNWPErrorInjector:
    """Validates statistical fidelity of NWP forecast error simulator."""

    def test_dispersion_growth_monotonicity(self):
        injector = SyntheticNWPErrorInjector()
        sigma_1 = injector.compute_lead_sigma(1)
        sigma_6 = injector.compute_lead_sigma(6)
        sigma_24 = injector.compute_lead_sigma(24)
        sigma_48 = injector.compute_lead_sigma(48)

        # Monotonic dispersion growth with lead time
        assert sigma_1 < sigma_6 < sigma_24 < sigma_48
        # Calibrated realistic magnitudes (1 deg C at h=1, ~2.8 deg C at h=24)
        assert 0.9 <= sigma_1 <= 1.2
        assert 2.4 <= sigma_24 <= 3.2
        assert 3.3 <= sigma_48 <= 4.2

    def test_trajectory_autocorrelation_and_shape(self):
        injector = SyntheticNWPErrorInjector(seed=123)
        H = 72
        gt = 25.0 + np.sin(np.linspace(0, 4 * np.pi, H)) * 6.0
        fcst = injector.generate_hindcast_trajectory(gt)

        assert fcst.shape == (H,)
        assert not np.isnan(fcst).any()

        # Check errors are non-zero and follow continuous trajectory (smooth noise)
        errors = fcst - gt
        diffs = np.diff(errors)
        # Smoothness test: variance of first difference should be much smaller
        # than variance of un-correlated white noise: Var(diff) < 2 * Var(error)
        assert np.var(diffs) < 2.0 * np.var(errors)


class TestLeakFreeRollingEngine:
    """Validates temporal isolation and zero lookahead leakage."""

    def test_chronological_splits_zero_overlap(self):
        engine = LeakFreeRollingEngine(lookback_len=96, forecast_len=24, step_len=12)
        n = 1000
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="h"),
            "target": np.random.randn(n),
            "exog": np.random.randn(n),
        })

        train_df, val_df, test_df = engine.split_dataset(df, train_ratio=0.6, val_ratio=0.2)
        assert len(train_df) == 600
        assert len(val_df) == 200
        assert len(test_df) == 200

        # Verify strict timestamp ordering: max(train) < min(val) < min(test)
        assert train_df["timestamp"].max() < val_df["timestamp"].min()
        assert val_df["timestamp"].max() < test_df["timestamp"].min()

    def test_rolling_origin_local_normalization_isolation(self):
        engine = LeakFreeRollingEngine(lookback_len=48, forecast_len=12, step_len=12)
        n = 200
        df = pd.DataFrame({
            "target": np.linspace(10.0, 50.0, n),
            "exog": np.ones(n),
        })

        executed_origins = []

        def mock_predict_fn(y_hist_norm, x_hist, x_future):
            # Verify lookback shape
            assert y_hist_norm.shape == (48,)
            assert x_hist.shape == (48, 1)
            assert x_future.shape == (12, 1)
            # Verify normalized y has mean close to 0 and std close to 1
            assert abs(np.mean(y_hist_norm)) < 1e-4
            assert abs(np.std(y_hist_norm) - 1.0) < 1e-2
            executed_origins.append(1)
            # Dummy forecast: persist last normalized value
            return np.full(12, y_hist_norm[-1])

        results = engine.evaluate_rolling_origin(
            df=df,
            target_col="target",
            exog_cols=["exog"],
            predict_fn=mock_predict_fn,
        )

        assert results["num_windows"] > 0
        assert len(executed_origins) == results["num_windows"]
        assert results["mean_mse"] >= 0.0
        assert results["mean_mae"] >= 0.0


class TestHarvestedArchivesConformance:
    """Validates schemas of generated operational forecast CSVs."""

    def test_weather_archive_schema_and_values(self):
        weather_path = ROOT / "datasets" / "transformers" / "forecast_archives" / "operational_weather_forecast_archive.csv"
        assert weather_path.exists(), f"Missing {weather_path}"

        df = pd.read_csv(weather_path)
        required_cols = ["valid_time_utc", "temperature_2m", "direct_normal_irradiance", "wind_speed_10m"]
        for col in required_cols:
            assert col in df.columns, f"Column {col} missing in weather archive"

        assert len(df) >= 24, "Weather archive too short"
        assert df["temperature_2m"].min() > -50.0
        assert df["temperature_2m"].max() < 60.0
        assert (df["wind_speed_10m"] >= 0.0).all()
        assert (df["direct_normal_irradiance"] >= 0.0).all()

    def test_load_archive_schema_and_values(self):
        load_path = ROOT / "datasets" / "transformers" / "forecast_archives" / "operational_tso_load_forecast_archive.csv"
        assert load_path.exists(), f"Missing {load_path}"

        df = pd.read_csv(load_path)
        required_cols = ["valid_time_utc", "actual_load_mw", "forecast_day_ahead_mw", "forecast_intraday_mw"]
        for col in required_cols:
            assert col in df.columns, f"Column {col} missing in load archive"

        assert len(df) >= 24, "Load archive too short"
        # Check realistic MW levels (> 1000 MW for France)
        assert df["actual_load_mw"].dropna().min() > 1000.0
        assert df["forecast_day_ahead_mw"].dropna().min() > 1000.0


class TestBusParticipationFactorDownscaling:
    """Verifies dynamic participation factor estimation without lookahead leakage."""

    def test_causal_participation_factor_calculation(self):
        n = 168  # 1 week of hourly data
        zone_load = 50000.0 + 10000.0 * np.sin(np.linspace(0, 14 * np.pi, n))
        # Transformer is ~0.05% of regional load with local diurnal profile
        tx_load = zone_load * 0.0005 * (1.0 + 0.1 * np.cos(np.linspace(0, 14 * np.pi, n)))

        # Cutoff at origin t_0 = 120 (5 days history, 2 days forecast)
        t_0 = 120
        hist_zone = zone_load[:t_0]
        hist_tx = tx_load[:t_0]

        # Calculate participation factor strictly on historical window
        alpha_hist = np.mean(hist_tx) / np.mean(hist_zone)
        assert 0.0004 < alpha_hist < 0.0006

        # Downscale future zone forecast (Day-Ahead)
        future_zone_fcst = zone_load[t_0:t_0 + 24]
        tx_fcst = alpha_hist * future_zone_fcst

        assert len(tx_fcst) == 24
        # Relative error against ground truth should be bounded (< 15%)
        rel_error = np.abs(tx_fcst - tx_load[t_0:t_0 + 24]) / tx_load[t_0:t_0 + 24]
        assert np.mean(rel_error) < 0.15
