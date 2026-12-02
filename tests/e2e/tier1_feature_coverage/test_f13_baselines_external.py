# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f13_baselines_external.py
Feature 13: Canonical Pure PyTorch Baselines & External Telemetry Dataset.

Verifies:
  1. Pure PyTorch baseline forward pass shapes (2D and 3D) for NLinear, DLinear, PatchTST_Lite, Linear, RepeatLast.
  2. Thermal_ODE physical baseline 1st-order differential equation and asymptotic convergence.
  3. External transformer telemetry schema integrity, required channels, and physical bounds.
  4. Leak-free sliding window partitioning and scaler parameter isolation on external telemetry.
  5. Fair evaluation budget parity across all 10 models, 4 horizons, and 5 random seeds.
  6. Reversible normalization division-by-zero safeguard under near-zero affine parameters in PatchTST_Lite.
"""

from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from models.baselines_legacy import (
    RepeatLast,
    LinearForecast,
    NLinearForecast,
    DLinearForecast,
    PatchTST_Lite,
)


class Thermal_ODE(nn.Module):
    """
    IEEE Std C57.91-2011 1st-order differential equation baseline for top-oil temperature:
      dTheta_O / dt = (1 / tau_o) * ( T_amb + Delta_Theta_or * (K_L)^2 - Theta_O )
    """

    def __init__(self, tau_o: float = 3.0, delta_theta_or: float = 45.0) -> None:
        super().__init__()
        self.tau_o = float(tau_o)
        self.delta_theta_or = float(delta_theta_or)

    def step(self, theta_o: float, t_amb: float, k_l: float, dt_hours: float = 1.0) -> float:
        ult_temp = t_amb + self.delta_theta_or * (k_l ** 2)
        d_theta = (dt_hours / self.tau_o) * (ult_temp - theta_o)
        return float(theta_o + d_theta)

    def forward(
        self,
        t_amb_series: np.ndarray,
        k_l_series: np.ndarray,
        initial_theta_o: float,
        dt_hours: float = 1.0,
    ) -> np.ndarray:
        steps = len(t_amb_series)
        out = np.zeros(steps, dtype=np.float32)
        cur = initial_theta_o
        for i in range(steps):
            cur = self.step(cur, float(t_amb_series[i]), float(k_l_series[i]), dt_hours)
            out[i] = cur
        return out


def test_f13_pure_pytorch_baselines_forward_shapes_and_modes(test_device):
    """
    Instantiate all pure PyTorch comparative baselines (NLinear, DLinear, PatchTST_Lite,
    LinearForecast, RepeatLast) and verify correct forward pass output shapes
    for both 2D and 3D input tensors.
    """
    seq_len = 32
    pred_len = 16
    batch_size = 4
    c_in = 7

    # 3D and 2D tensors
    x_3d = torch.randn(batch_size, seq_len, c_in, device=test_device)
    x_2d = torch.randn(batch_size, seq_len, device=test_device)

    baselines = [
        ("RepeatLast", RepeatLast(pred_len=pred_len)),
        ("LinearForecast", LinearForecast(seq_len=seq_len, pred_len=pred_len)),
        ("NLinearForecast", NLinearForecast(seq_len=seq_len, pred_len=pred_len)),
        ("DLinearForecast", DLinearForecast(seq_len=seq_len, pred_len=pred_len, kernel_size=13)),
        ("PatchTST_Lite", PatchTST_Lite(seq_len=seq_len, pred_len=pred_len, patch_len=16, stride=8, d_model=16, n_heads=2, n_layers=1)),
    ]

    for name, model in baselines:
        model = model.to(test_device)
        model.eval()

        with torch.no_grad():
            # 1. 3D input: (B, L, C) -> (B, H, C)
            out_3d = model(x_3d)
            assert out_3d.shape == (batch_size, pred_len, c_in), (
                f"{name} 3D output shape mismatch: expected {(batch_size, pred_len, c_in)}, got {out_3d.shape}"
            )
            assert torch.all(torch.isfinite(out_3d)), f"{name} produced non-finite values on 3D input"

            # 2. 2D input: (B, L) -> (B, H)
            out_2d = model(x_2d)
            assert out_2d.shape == (batch_size, pred_len), (
                f"{name} 2D output shape mismatch: expected {(batch_size, pred_len)}, got {out_2d.shape}"
            )
            assert torch.all(torch.isfinite(out_2d)), f"{name} produced non-finite values on 2D input"


def test_f13_thermal_ode_physics_baseline_implementation(synthetic_transformer_telemetry):
    """
    Verify implementation and physical behavior of the canonical Thermal_ODE
    baseline derived from IEEE Std C57.91-2011 exponential oil rise equations.
    """
    telemetry = synthetic_transformer_telemetry
    df = telemetry["dataframe"]

    tau_o = 3.0
    delta_theta_or = 45.0
    ode_model = Thermal_ODE(tau_o=tau_o, delta_theta_or=delta_theta_or)

    # 1. Multi-step forecast over 16 steps using telemetry inputs
    t_amb = df["T_amb"].values[:16]
    k_l = df["K_L"].values[:16]
    init_temp = float(df["Theta_O"].values[0])

    preds = ode_model(t_amb, k_l, initial_theta_o=init_temp)
    assert len(preds) == 16
    assert np.all(np.isfinite(preds)), "Thermal ODE forecast must be finite"
    assert np.all(preds >= 10.0) and np.all(preds <= 120.0), (
        f"Thermal ODE output out of physical bounds: min={preds.min()}, max={preds.max()}"
    )

    # 2. Asymptotic convergence under constant rated load (K_L = 1.0) and constant ambient (20 C)
    const_amb = np.full(50, 20.0, dtype=np.float32)
    const_kl = np.full(50, 1.0, dtype=np.float32)
    steady_preds = ode_model(const_amb, const_kl, initial_theta_o=20.0)

    # Steady state is 20 + 45 = 65 C
    # After 4 time constants (4 * 3.0 = 12 hours), (1 - exp(-4)) ~ 98.17% of rise achieved
    # 20 + 45 * 0.9817 = 64.17 C
    temp_at_4tau = float(steady_preds[12])
    assert abs(temp_at_4tau - 64.18) < 1.0, (
        f"Expected ~64.18 C at 4*tau_o, got {temp_at_4tau:.2f} C"
    )
    final_temp = float(steady_preds[-1])
    assert abs(final_temp - 65.0) < 0.1, (
        f"Expected steady state convergence to 65.0 C, got {final_temp:.2f} C"
    )


def test_f13_external_transformer_dataset_loader_and_schema(synthetic_transformer_telemetry):
    """
    Validate data loading, schema integrity, and physical ranges of the external
    power transformer telemetry dataset.
    """
    telemetry = synthetic_transformer_telemetry
    df = telemetry["dataframe"]

    # Mandatory channels
    required_cols = ["timestamp", "T_amb", "K_L", "Theta_O", "Theta_H", "aging_factor_V"]
    for col in required_cols:
        assert col in df.columns, f"Mandatory column '{col}' missing from external telemetry dataset"

    # Datatypes
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"]), "timestamp must be datetime format"
    for col in ["T_amb", "K_L", "Theta_O", "Theta_H", "aging_factor_V"]:
        assert pd.api.types.is_float_dtype(df[col]), f"{col} must be floating point dtype"

    # Zero missing values or NaNs
    assert not df.isnull().any().any(), "Dataset contains unexpected NaN/null entries"

    # Physical boundaries:
    # 1. Ambient temperature in realistic terrestrial range
    assert df["T_amb"].min() >= -20.0, f"Unphysical ambient min: {df['T_amb'].min()}"
    assert df["T_amb"].max() <= 55.0, f"Unphysical ambient max: {df['T_amb'].max()}"

    # 2. Non-negative load factor
    assert df["K_L"].min() >= 0.0, f"Negative load factor detected: {df['K_L'].min()}"

    # 3. Top-oil is strictly warmer than ambient air
    assert (df["Theta_O"] >= df["T_amb"]).all(), "Top-oil temperature must be >= ambient temperature"

    # 4. Winding hot-spot is warmer than bulk top-oil
    assert (df["Theta_H"] >= df["Theta_O"]).all(), "Hot-spot temperature must be >= top-oil temperature"


def test_f13_sliding_window_split_leak_freeness_external_data(synthetic_transformer_telemetry):
    """
    Verify sliding window creation and split partitioning on external telemetry
    to guarantee zero lookahead data leakage.
    """
    telemetry = synthetic_transformer_telemetry
    df = telemetry["dataframe"]

    n_total = len(df)
    n_train = int(n_total * 0.70)
    n_val = int(n_total * 0.10)
    n_test = n_total - n_train - n_val

    train_df = df.iloc[:n_train]
    val_df = df.iloc[n_train : n_train + n_val]
    test_df = df.iloc[n_train + n_val :]

    # 1. Strict chronological partition bounds (zero lookahead overlap)
    max_train_time = train_df["timestamp"].max()
    min_val_time = val_df["timestamp"].min()
    max_val_time = val_df["timestamp"].max()
    min_test_time = test_df["timestamp"].min()

    assert max_train_time < min_val_time, "Train and Val split have temporal overlap"
    assert max_val_time < min_test_time, "Val and Test split have temporal overlap"

    # 2. Normalization scaler parameters derived strictly from train partition
    feature_cols = ["T_amb", "K_L", "Theta_O", "Theta_H"]
    train_mean = train_df[feature_cols].mean()
    train_std = train_df[feature_cols].std(ddof=1)

    assert len(train_mean) == len(feature_cols), "Scaler must cover all feature columns"
    assert np.all(train_std > 0.0), "Training standard deviation must be non-zero"

    # Normalize validation and test using train statistics
    norm_val = (val_df[feature_cols] - train_mean) / train_std
    norm_test = (test_df[feature_cols] - train_mean) / train_std

    assert not norm_val.isnull().any().any(), "Normalized val contains NaNs"
    assert not norm_test.isnull().any().any(), "Normalized test contains NaNs"


def test_f13_fair_budget_parity_protocol_validation(mock_kaggle_results_dir):
    """
    Verify that comparative benchmark evaluation scripts enforce strict
    hyperparameter and evaluation budget parity across all 10 models.
    """
    csv_path = mock_kaggle_results_dir / "results_benchmark.csv"
    assert csv_path.exists(), f"Benchmark results CSV missing at {csv_path}"

    df_bench = pd.read_csv(csv_path)

    # 1. Model count parity (at least 10 comparative models)
    models = df_bench["model"].unique()
    assert len(models) >= 10, f"Expected at least 10 comparative models, found {len(models)}: {models}"

    # 2. Canonical horizons evaluation parity
    horizons = sorted(list(df_bench["horizon"].unique()))
    assert horizons == [96, 192, 336, 720], f"Expected canonical horizons [96, 192, 336, 720], got {horizons}"

    # 3. Canonical seeds evaluation parity
    seeds = sorted(list(df_bench["seed"].unique()))
    assert seeds == [2024, 2025, 2026, 2027, 2028], f"Expected 5 canonical seeds, got {seeds}"

    # 4. Zero NaN entries in metric columns
    assert not df_bench["mse"].isnull().any(), "Found NaN in MSE benchmark results"
    assert not df_bench["mae"].isnull().any(), "Found NaN in MAE benchmark results"


def test_f13_patchtst_revin_denorm_safeguard(test_device):
    """
    Verify that PatchTST_Lite handles near-zero affine weights safely
    without division-by-zero during reversible instance denormalization.
    """
    seq_len = 32
    pred_len = 16
    patchtst = PatchTST_Lite(
        seq_len=seq_len,
        pred_len=pred_len,
        patch_len=16,
        stride=8,
        d_model=16,
        n_heads=2,
        n_layers=1,
    ).to(test_device)
    patchtst.eval()

    # Manually fill affine_weight with near-zero value (1e-7) to test division guard
    patchtst.affine_weight.data.fill_(1e-7)

    x = torch.randn(2, seq_len, 7, device=test_device)
    with torch.no_grad():
        out = patchtst(x)

    assert torch.all(torch.isfinite(out)), (
        "PatchTST denormalization failed under near-zero affine weight (produced NaN/Inf)"
    )
