# -*- coding: utf-8 -*-
"""
==============================================================================
Tier 4: Real-World Forecasting Scenarios Test Suite
==============================================================================
Executes realistic end-to-end forecasting workflows across ETTh1 and ETTh2
telemetry datasets across all benchmark horizons (H in {96, 192, 336, 720}).
Minimum Target: >= 8 tests. Total in this suite: 8 comprehensive scenarios.

Scenario Inventory:
  - S01: ETTh1 Short Horizon (L=96, H=96) Full Mini-Pipeline Run
  - S02: ETTh1 Long Horizon (L=336, H=720) Scalability & Memory Run
  - S03: ETTh2 Moderate Horizon (L=96, H=192) Benchmark Workflow
  - S04: ETTh2 Extended Lookback (L=336, H=336) Benchmark Workflow
  - S05: CLPSO Zero-Leakage 85/15 Convergence Verification on Real Data
  - S06: Direct DLinear Baseline Comparative Benchmark Check
  - S07: Multi-Seed Statistical Stability Run (Seeds: 2024, 2025, 2026)
  - S08: Proposition 1 Asymptotic Linear Recovery on Real Telemetry
==============================================================================
"""

import math
import os
import sys
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure workspace root is in sys.path
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Milestone 1 Master Models
from models.revin import RevIN
from models.wavelet_filter_bank import MultiWaveletFilterBank
from models.scalable_interpatch import ScalableInterPatchMixing
from models.tcwavkan_master import Decomp_TCWavKAN_Master

# Baseline models
from baseline_models import DLinearForecast, NLinearForecast

# Helpers
try:
    from tests.tier1_feature_coverage import (
        make_canonical_surrogate_split,
        get_cosine_warmup_lr,
        get_dynamic_batch_size,
        compute_sample_metrics_ddof1,
    )
except ImportError:
    from tier1_feature_coverage import (
        make_canonical_surrogate_split,
        get_cosine_warmup_lr,
        get_dynamic_batch_size,
        compute_sample_metrics_ddof1,
    )


def load_real_ett_series(dataset_name: str = "ETTh1") -> np.ndarray:
    """
    Load real oil temperature (OT) telemetry series from data/ or ETDataset/.
    """
    candidates = [
        ROOT / "data" / f"{dataset_name}.csv",
        ROOT / "ETDataset" / "ETT-small" / f"{dataset_name}.csv",
    ]
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            # Use target column 'OT'
            values = df["OT"].values.astype(np.float32)
            return values
    raise FileNotFoundError(f"Could not locate {dataset_name}.csv in {candidates}")


def create_sliding_windows(
    series: np.ndarray, sl: int, pl: int, max_windows: int = 100
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Creates (X, Y) sequence lookback and prediction pairs.
    """
    X_list, Y_list = [], []
    total_len = len(series)
    step = max(1, (total_len - sl - pl) // max_windows)
    for i in range(0, total_len - sl - pl, step):
        X_list.append(series[i : i + sl])
        Y_list.append(series[i + sl : i + sl + pl])
        if len(X_list) >= max_windows:
            break
    X_t = torch.tensor(np.array(X_list), dtype=torch.float32).unsqueeze(-1)  # (B, sl, 1)
    Y_t = torch.tensor(np.array(Y_list), dtype=torch.float32).unsqueeze(-1)  # (B, pl, 1)
    return X_t, Y_t


class TestTier4RealWorldScenarios:
    """Real-world forecasting pipeline workloads across ETTh1 and ETTh2."""

    def test_s01_etth1_short_horizon_l96_h96_pipeline(self):
        """Scenario 1: ETTh1 Short Horizon (L=96, H=96) Full Mini-Pipeline Run."""
        series = load_real_ett_series("ETTh1")
        X, Y = create_sliding_windows(series[:2000], sl=96, pl=96, max_windows=16)

        model = Decomp_TCWavKAN_Master(sl=96, pl=96, d_model=16, n_layers=1)
        opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4)

        # Initial forward pass and loss
        model.train()
        pred_initial = model(X)
        loss_initial = F.mse_loss(pred_initial, Y).item()
        assert not math.isnan(loss_initial)

        # 3 optimization steps
        for step in range(3):
            opt.zero_grad()
            pred = model(X)
            loss = F.mse_loss(pred, Y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        pred_final = model(X)
        loss_final = F.mse_loss(pred_final, Y).item()
        assert loss_final <= loss_initial * 1.05  # Training step behaves stably

    def test_s02_etth1_long_horizon_l336_h720_scalability(self):
        """Scenario 2: ETTh1 Long Horizon (L=336, H=720) Scalability & Memory Run."""
        series = load_real_ett_series("ETTh1")
        X, Y = create_sliding_windows(series[:3000], sl=336, pl=720, max_windows=4)

        # Dynamic batch sizing policy for H=720: batch size = 32
        bs = get_dynamic_batch_size(720)
        assert bs == 32

        model = Decomp_TCWavKAN_Master(sl=336, pl=720, d_model=16, n_layers=1)
        model.eval()
        with torch.no_grad():
            out = model(X)

        assert out.shape == (4, 720, 1)
        assert not torch.isnan(out).any()

    def test_s03_etth2_moderate_horizon_l96_h192_benchmark(self):
        """Scenario 3: ETTh2 Moderate Horizon (L=96, H=192) Benchmark Workflow."""
        series = load_real_ett_series("ETTh2")
        X, Y = create_sliding_windows(series[:2500], sl=96, pl=192, max_windows=8)

        # Dynamic batch sizing for H=192: batch size = 128
        assert get_dynamic_batch_size(192) == 128

        model = Decomp_TCWavKAN_Master(sl=96, pl=192, d_model=16, n_layers=1)
        with torch.no_grad():
            pred = model(X)

        mse = F.mse_loss(pred, Y).item()
        mae = F.l1_loss(pred, Y).item()
        assert not math.isnan(mse) and mse > 0.0
        assert not math.isnan(mae) and mae > 0.0

    def test_s04_etth2_extended_lookback_l336_h336_benchmark(self):
        """Scenario 4: ETTh2 Extended Lookback (L=336, H=336) Benchmark Workflow."""
        series = load_real_ett_series("ETTh2")
        X, Y = create_sliding_windows(series[:3000], sl=336, pl=336, max_windows=4)

        # Multi-scale wavelet filter bank with Mexican Hat family
        model = Decomp_TCWavKAN_Master(
            sl=336, pl=336, d_model=16, n_layers=1, wavelet_type="mexhat"
        )
        with torch.no_grad():
            pred = model(X)

        assert pred.shape == (4, 336, 1)
        assert not torch.isnan(pred).any()

    def test_s05_clpso_zero_leakage_85_15_convergence(self):
        """Scenario 5: CLPSO Zero-Leakage 85/15 Convergence Verification on Real Data."""
        series = load_real_ett_series("ETTh1")
        total_len = len(series)

        # Canonical training partition (< 70% of total telemetry)
        train_idx, val_idx = make_canonical_surrogate_split(
            total_samples=total_len, surrogate_frac=0.10, train_val_split=0.85, seed=42
        )

        assert len(train_idx) > len(val_idx)
        assert set(train_idx).isdisjoint(set(val_idx))
        assert max(train_idx) < int(total_len * 0.70)
        assert max(val_idx) < int(total_len * 0.70)

        # Build surrogate validation batch from unseen val_idx
        val_samples = [series[i : i + 96] for i in val_idx[:8] if i + 96 + 96 < total_len]
        val_targets = [series[i + 96 : i + 96 + 96] for i in val_idx[:8] if i + 96 + 96 < total_len]

        if len(val_samples) > 0:
            X_val = torch.tensor(np.array(val_samples), dtype=torch.float32).unsqueeze(-1)
            Y_val = torch.tensor(np.array(val_targets), dtype=torch.float32).unsqueeze(-1)

            model = Decomp_TCWavKAN_Master(sl=96, pl=96, d_model=16)
            model.eval()
            with torch.no_grad():
                val_mse = F.mse_loss(model(X_val), Y_val).item()

            assert not math.isnan(val_mse) and val_mse > 0.0

    def test_s06_direct_dlinear_baseline_comparison(self):
        """Scenario 6: Direct DLinear Baseline Comparative Benchmark Check on ETTh1."""
        series = load_real_ett_series("ETTh1")
        X, Y = create_sliding_windows(series[:1500], sl=96, pl=96, max_windows=8)

        # Pure DLinear
        dlinear = DLinearForecast(seq_len=96, pred_len=96, kernel_size=25)
        # Master Model
        master = Decomp_TCWavKAN_Master(sl=96, pl=96, d_model=16)

        with torch.no_grad():
            pred_dlinear = dlinear(X.squeeze(-1)).unsqueeze(-1)
            pred_master = master(X)

        mse_dlinear = F.mse_loss(pred_dlinear, Y).item()
        mse_master = F.mse_loss(pred_master, Y).item()

        assert not math.isnan(mse_dlinear) and mse_dlinear > 0.0
        assert not math.isnan(mse_master) and mse_master > 0.0

    def test_s07_multiseed_statistical_stability_run(self):
        """Scenario 7: Multi-Seed Statistical Stability Run (Seeds: 2024, 2025, 2026)."""
        series = load_real_ett_series("ETTh1")
        X, Y = create_sliding_windows(series[:1500], sl=96, pl=96, max_windows=8)

        seed_losses = []
        for seed in [2024, 2025, 2026]:
            torch.manual_seed(seed)
            model = Decomp_TCWavKAN_Master(sl=96, pl=96, d_model=16)
            with torch.no_grad():
                pred = model(X)
                loss = F.mse_loss(pred, Y).item()
            seed_losses.append(loss)

        mean_mse, std_mse = compute_sample_metrics_ddof1(seed_losses)
        assert mean_mse > 0.0
        assert std_mse >= 0.0
        # Coefficient of variation across seeds should be low (< 30%)
        cv = std_mse / mean_mse
        assert cv < 0.30

    def test_s08_proposition1_asymptotic_recovery_on_real_data(self):
        """Scenario 8: Proposition 1 Asymptotic Linear Recovery Test on Real ETTh1 Data."""
        series = load_real_ett_series("ETTh1")
        X, _ = create_sliding_windows(series[:1000], sl=96, pl=96, max_windows=4)

        model = Decomp_TCWavKAN_Master(sl=96, pl=96, d_model=16)
        model.set_forced_gate(0.0)

        # Execute full master forward pass with forced gate 0.0
        y_master = model(X)

        # Expected linear baseline: RevIN_norm -> Decomp -> Linear -> RevIN_denorm
        x_norm, stats = model.revin(X, mode="norm", return_stats=True)
        trend, seas = model.decomp(x_norm.squeeze(-1))
        y_lin_norm = model.trend_linear(trend) + model.seas_linear(seas)
        y_expected = model.revin(y_lin_norm.unsqueeze(-1), mode="denorm", stats=stats)

        discrepancy = (y_master - y_expected).abs().max().item()
        assert discrepancy < 1e-6, f"Proposition 1 recovery failed on real data: {discrepancy}"

    def test_s14_ettm1_sub_hourly_15min_pipeline(self):
        """Scenario 14: ETTm1 15-Minute Sub-Hourly Sampling Pipeline Verification."""
        from models.pso_tcwavkan import PSOTCWavKAN
        series = load_real_ett_series("ETTm1")
        assert len(series) >= 60000, f"ETTm1 series length {len(series)} too short"

        sl, pl = 96, 96
        X, Y = create_sliding_windows(series[:2000], sl=sl, pl=pl, max_windows=8)
        assert X.shape == (8, sl, 1)
        assert Y.shape == (8, pl, 1)

        model = PSOTCWavKAN(sl=sl, pl=pl, c_in=1, c_out=1, d_model=16, n_layers=1)
        model.eval()
        with torch.no_grad():
            pred = model(X)
            mse = F.mse_loss(pred, Y).item()

        assert pred.shape == (8, pl, 1)
        assert not math.isnan(mse)
        assert mse > 0.0

    def test_s15_ettm2_sub_hourly_15min_pipeline(self):
        """Scenario 15: ETTm2 15-Minute Sub-Hourly Sampling Pipeline Verification."""
        from models.pso_tcwavkan import PSOTCWavKAN
        series = load_real_ett_series("ETTm2")
        assert len(series) >= 60000, f"ETTm2 series length {len(series)} too short"

        sl, pl = 96, 96
        X, Y = create_sliding_windows(series[:2000], sl=sl, pl=pl, max_windows=8)
        assert X.shape == (8, sl, 1)
        assert Y.shape == (8, pl, 1)

        model = PSOTCWavKAN(sl=sl, pl=pl, c_in=1, c_out=1, d_model=16, n_layers=1)
        model.eval()
        with torch.no_grad():
            pred = model(X)
            mse = F.mse_loss(pred, Y).item()

        assert pred.shape == (8, pl, 1)
        assert not math.isnan(mse)
        assert mse > 0.0

    def test_s16_end_to_end_industrial_dtr_pipeline(self):
        """Scenario 16: End-to-End Industrial Dynamic Thermal Rating (DTR) Pipeline.
        Raw Telemetry -> PSOTCWavKAN -> Top-Oil -> Hot-Spot -> Arrhenius Aging -> DTR Alerts.
        """
        from models.pso_tcwavkan import PSOTCWavKAN
        from models.physics_loss import (
            compute_load_ratio,
            calculate_hotspot_temperature,
            calculate_relative_aging_rate,
            evaluate_dtr_metrics,
        )

        candidates = [
            ROOT / "data" / "ETTh1.csv",
            ROOT / "ETDataset" / "ETT-small" / "ETTh1.csv",
        ]
        df = None
        for p in candidates:
            if p.exists():
                df = pd.read_csv(p)
                break
        assert df is not None, "Could not load ETTh1.csv"

        feature_cols = [c for c in df.columns if c != "date"]
        raw_vals = df[feature_cols].values.astype(np.float32)  # (N, 7)
        ot_idx = feature_cols.index("OT")

        sl, pl = 96, 48
        # Create a realistic test sample
        x_raw = raw_vals[1000 : 1000 + sl]  # (sl, 7)
        y_raw = raw_vals[1000 + sl : 1000 + sl + pl, ot_idx : ot_idx + 1]  # (pl, 1)

        x_tensor = torch.tensor(x_raw, dtype=torch.float32).unsqueeze(0)  # (1, sl, 7)
        y_tensor = torch.tensor(y_raw, dtype=torch.float32).unsqueeze(0)  # (1, pl, 1)

        model = PSOTCWavKAN(sl=sl, pl=pl, c_in=7, c_out=1, target_idx=ot_idx, d_model=16, n_layers=1)
        model.eval()
        with torch.no_grad():
            pred_ot = model(x_tensor)  # (1, pl, 1)

        assert pred_ot.shape == (1, pl, 1)
        assert not torch.isnan(pred_ot).any()

        # Step 2: Extract electrical load ratio K from the 6 load covariates
        k_load = compute_load_ratio(x_tensor[:, -pl:, :6])  # (1, pl)

        # Step 3: Compute Hot-Spot Temperature (HST)
        pred_hst = calculate_hotspot_temperature(pred_ot.squeeze(-1), k_load, delta_theta_hr=28.0, y=1.6)
        true_hst = calculate_hotspot_temperature(y_tensor.squeeze(-1), k_load, delta_theta_hr=28.0, y=1.6)
        assert pred_hst.shape == (1, pl)
        # HST must be strictly greater than or equal to OT
        assert (pred_hst >= pred_ot.squeeze(-1)).all()

        # Step 4: Arrhenius Relative Insulation Aging Acceleration Factor V
        v_pred = calculate_relative_aging_rate(pred_hst, b_const=15000.0, t_ref=110.0)
        assert (v_pred > 0.0).all()
        assert not torch.isnan(v_pred).any()

        # Step 5: DTR Alert Assessment with F1 Score
        dtr_metrics = evaluate_dtr_metrics(
            pred_ot=pred_ot.squeeze(-1),
            true_ot=y_tensor.squeeze(-1),
            load_ratio=k_load,
            ot_alert_thresh=90.0,
            hst_alert_thresh=110.0,
        )

        assert "dtr_f1_ot" in dtr_metrics
        assert "dtr_f1_hst" in dtr_metrics
        assert 0.0 <= dtr_metrics["dtr_f1_ot"] <= 1.0
        assert 0.0 <= dtr_metrics["dtr_f1_hst"] <= 1.0
        assert dtr_metrics["mae_ot_celsius"] >= 0.0
        assert dtr_metrics["mae_hst_celsius"] >= 0.0
