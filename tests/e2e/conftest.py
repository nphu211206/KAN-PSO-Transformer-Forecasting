# -*- coding: utf-8 -*-
"""
tests/e2e/conftest.py — Global Pytest Fixtures & Telemetry Harness for PSO-TCWavKAN E2E Testing.

Provides:
  1. Deterministic Seeding Fixture (`deterministic_seed`)
  2. Device Fixture (`test_device`)
  3. Adaptive Model Factory (`model_factory`) supporting refactored `models.pso_tcwavkan.PSOTCWavKAN`
     and legacy `models.tcwavkan_master.Decomp_TCWavKAN_Master` without private monkeypatches.
  4. Fast in-memory synthetic telemetry generators for 7-channel ETT (`synthetic_ett_multivariate_series`)
     and IEEE Std C57.91-2011 physical transformer telemetry (`synthetic_transformer_telemetry`).
  5. Micro-DataLoaders for rapid sub-second CPU training smoke runs.
  6. Synthetic Kaggle execution log fixtures (`mock_kaggle_results_dir`) for artifact/stats testing.
"""

from datetime import datetime, timedelta
import importlib
import inspect
import json
import os
from pathlib import Path
import random
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset


# ==============================================================================
# 1. Determinism & Hardware Fixtures
# ==============================================================================

@pytest.fixture(autouse=True)
def deterministic_seed():
    """
    Autouse fixture that sets seeds across random, numpy, and torch to ensure
    bitwise reproducibility for all tests in the E2E suite.
    """
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


@pytest.fixture(scope="session")
def test_device() -> torch.device:
    """
    Session-scoped fixture returning torch.device('cuda' if available else 'cpu').
    Guarantees clean execution on CPU-only local environments.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 2. Adaptive Model Factory Fixture & Wrapper
# ==============================================================================

@pytest.fixture
def minimal_model_config() -> Dict[str, Any]:
    """
    Lightweight model hyperparameters optimized for sub-second CPU evaluation:
    B=2, L=32, H=16, C=7, D=16, K=3.
    """
    return {
        "seq_len": 32,
        "pred_len": 16,
        "c_in": 7,
        "d_model": 16,
        "n_layers": 1,
        "K": 3,
        "drop": 0.05,
        "kernel_sizes": (13, 25),
        "affine_revin": True,
        "use_router": True,
        "wavelet_type": "morlet",
    }


class AdaptiveModelWrapper(nn.Module):
    """
    Opaque-box wrapper standardizing the interface across both refactored
    models.pso_tcwavkan.PSOTCWavKAN and legacy models.tcwavkan_master.Decomp_TCWavKAN_Master.
    
    Provides uniform:
      - forward(x) -> y_pred (or (y_pred, routing, phys_loss))
      - predict(x) -> y_pred tensor
      - properties: num_parameters, is_multivariate, device, _raw_model
    """

    def __init__(
        self,
        underlying_model: nn.Module,
        c_in: int = 7,
        mode: str = "M->S",
        target_channel: int = -1,
    ):
        super().__init__()
        self.underlying_model = underlying_model
        self._raw_model_attr = underlying_model
        self.c_in = c_in
        self.mode = mode
        self.target_channel = target_channel

    @property
    def _raw_model(self) -> nn.Module:
        """Direct access to the underlying model instance."""
        return self.underlying_model

    def forward(self, x: torch.Tensor, **kwargs) -> Any:
        raw_out = self.underlying_model(x, **kwargs)
        if isinstance(raw_out, tuple):
            pred = raw_out[0]
            # If M->S mode is requested but underlying output has all channels, slice target OT
            if self.mode == "M->S" and pred.shape[-1] == self.c_in and self.c_in > 1:
                if self.target_channel == -1 or self.target_channel == self.c_in - 1:
                    pred = pred[:, :, -1:]
                else:
                    pred = pred[:, :, self.target_channel : self.target_channel + 1]
            return (pred,) + raw_out[1:]
        else:
            pred = raw_out
            if self.mode == "M->S" and pred.shape[-1] == self.c_in and self.c_in > 1:
                if self.target_channel == -1 or self.target_channel == self.c_in - 1:
                    pred = pred[:, :, -1:]
                else:
                    pred = pred[:, :, self.target_channel : self.target_channel + 1]
            return pred

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluates model in eval mode without gradients and returns prediction tensor."""
        self.eval()
        with torch.no_grad():
            out = self.forward(x)
            if isinstance(out, tuple):
                return out[0]
            return out

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def static_memory_mb(self) -> float:
        return sum(p.numel() * p.element_size() for p in self.parameters()) / (1024.0 ** 2)


def create_forecasting_model(
    test_device: Optional[torch.device] = None,
    seq_len: int = 32,
    pred_len: int = 16,
    c_in: int = 7,
    d_model: int = 16,
    n_layers: int = 1,
    K: int = 3,
    drop: float = 0.05,
    kernel_sizes: Tuple[int, ...] = (13, 25),
    mode: str = "M->S",
    target_channel: int = -1,
    **extra_kwargs,
) -> AdaptiveModelWrapper:
    """
    Creates an opaque-box forecasting model resolving either:
      1. models.pso_tcwavkan.PSOTCWavKAN
      2. models.pso_tcwavkan.PSO_TCWavKAN
      3. models.pso_tcwavkan.Decomp_TCWavKAN_Master
      4. models.tcwavkan_master.Decomp_TCWavKAN_Master
      5. models.tcwavkan_master.TCWavKAN
    Adapts kwargs transparently based on the target class's __init__ signature.
    """
    if test_device is None:
        test_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    candidates = [
        ("models.pso_tcwavkan", "PSOTCWavKAN"),
        ("models.pso_tcwavkan", "PSO_TCWavKAN"),
        ("models.pso_tcwavkan", "Decomp_TCWavKAN_Master"),
        ("models.tcwavkan_master", "Decomp_TCWavKAN_Master"),
        ("models.tcwavkan_master", "TCWavKAN"),
    ]

    target_cls = None
    for mod_name, cls_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, cls_name):
                target_cls = getattr(mod, cls_name)
                break
        except (ImportError, ModuleNotFoundError):
            continue

    if target_cls is None:
        raise RuntimeError(
            "Unable to resolve any TCWavKAN model class. Expected either "
            "models.pso_tcwavkan.PSOTCWavKAN, models.pso_tcwavkan.PSO_TCWavKAN, or models.tcwavkan_master.Decomp_TCWavKAN_Master."
        )

    sig = inspect.signature(target_cls.__init__)
    accepted = sig.parameters.keys()

    # Build kwarg mapping
    kw: Dict[str, Any] = {}
    if "seq_len" in accepted:
        kw["seq_len"] = seq_len
    elif "sl" in accepted:
        kw["sl"] = seq_len

    if "pred_len" in accepted:
        kw["pred_len"] = pred_len
    elif "pl" in accepted:
        kw["pl"] = pred_len

    if "c_in" in accepted:
        kw["c_in"] = c_in
    elif "num_features" in accepted:
        kw["num_features"] = c_in
    elif "in_channels" in accepted:
        kw["in_channels"] = c_in

    if "d_model" in accepted:
        kw["d_model"] = d_model

    if "n_layers" in accepted:
        kw["n_layers"] = n_layers

    if "K" in accepted:
        kw["K"] = K

    if "drop" in accepted:
        kw["drop"] = drop
    elif "dropout" in accepted:
        kw["dropout"] = drop

    if "kernel_sizes" in accepted:
        kw["kernel_sizes"] = kernel_sizes

    for k, v in extra_kwargs.items():
        if k in accepted:
            kw[k] = v

    raw_model = target_cls(**kw)
    raw_model.to(test_device)
    return AdaptiveModelWrapper(raw_model, c_in=c_in, mode=mode, target_channel=target_channel)


@pytest.fixture
def model_factory(test_device: torch.device) -> Callable[..., AdaptiveModelWrapper]:
    """
    Dynamic model factory fixture that creates an opaque-box forecasting model.
    """
    return lambda **kwargs: create_forecasting_model(test_device=test_device, **kwargs)


# ==============================================================================
# 3. Synthetic Telemetry Generators (Fast, Pure NumPy, In-Memory)
# ==============================================================================

def generate_synthetic_ett(
    n_steps: int = 500,
    dt_hours: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Generates realistic 7-channel multivariate ETT telemetry in < 5 ms:
      Channels: [HUFL, HULL, MUFL, MULL, LUFL, LULL, OT]
      Coupled via diurnal load cycles and 1st-order discrete thermal lag.
    """
    rng = np.random.RandomState(seed)
    t = np.arange(n_steps, dtype=np.float32) * dt_hours

    # Diurnal (24h) and weekly (168h) periodic patterns
    theta_d = np.sin(2.0 * np.pi * t / 24.0)
    theta_w = np.sin(2.0 * np.pi * t / 168.0)
    t_amb = 20.0 + 8.0 * np.sin(2.0 * np.pi * (t - 9.0) / 24.0)

    # Base electrical load profile with realistic noise
    i_load = 0.6 + 0.3 * theta_d + 0.1 * theta_w + rng.normal(0, 0.02, size=n_steps)
    i_load = np.clip(i_load, 0.1, 1.5)

    hufl = i_load * 1.0 + rng.normal(0, 0.02, size=n_steps)
    hull = i_load * 0.8 + rng.normal(0, 0.03, size=n_steps)
    mufl = i_load * 0.7 + 0.1 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0, 0.02, size=n_steps)
    mull = i_load * 0.5 + rng.normal(0, 0.02, size=n_steps)
    lufl = i_load * 0.4 + rng.normal(0, 0.015, size=n_steps)
    lull = i_load * 0.3 + rng.normal(0, 0.015, size=n_steps)

    # Top-Oil Temperature (OT) modeled as 1st-order thermal lag:
    # dTheta_O/dt = (1/tau_o) * (T_amb + delta_theta_or * I^2 - Theta_O)
    ot = np.zeros(n_steps, dtype=np.float32)
    ot[0] = 45.0
    tau_o = 3.0  # hours
    delta_theta_or = 45.0  # rated rise in deg C

    for step in range(1, n_steps):
        ot[step] = ot[step - 1] + (dt_hours / tau_o) * (
            t_amb[step] + delta_theta_or * (i_load[step] ** 2) - ot[step - 1]
        )

    series = np.column_stack([hufl, hull, mufl, mull, lufl, lull, ot]).astype(np.float32)
    return series


@pytest.fixture
def synthetic_ett_multivariate_series() -> np.ndarray:
    """Fixture providing (500, 7) float32 numpy array of coupled ETT series."""
    return generate_synthetic_ett(n_steps=500, dt_hours=1.0, seed=42)


@pytest.fixture
def synthetic_ett_df(synthetic_ett_multivariate_series: np.ndarray) -> pd.DataFrame:
    """Fixture providing pandas DataFrame representation of synthetic ETT telemetry."""
    cols = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    start_time = datetime(2024, 1, 1, 0, 0, 0)
    dates = [start_time + timedelta(hours=i) for i in range(len(synthetic_ett_multivariate_series))]
    df = pd.DataFrame(synthetic_ett_multivariate_series, columns=cols)
    df.insert(0, "date", dates)
    return df


def generate_transformer_telemetry(
    n_steps: int = 500,
    dt_hours: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Generates coupled IEEE Std C57.91-2011 physical transformer telemetry:
      - Ambient temperature Tamb (deg C)
      - Load factor K_L (per-unit)
      - Top-Oil Temperature Theta_O (deg C)
      - Hot-Spot Temperature Theta_H (deg C)
      - Relative Insulation Aging Acceleration Factor V = exp(15000/383.15 - 15000/(Theta_H + 273.15))
    """
    rng = np.random.RandomState(seed)
    t = np.arange(n_steps, dtype=np.float32) * dt_hours

    # 1. Ambient temperature
    t_amb = 20.0 + 10.0 * np.sin(2.0 * np.pi * (t - 9.0) / 24.0) + rng.normal(0, 0.5, size=n_steps)

    # 2. Per-unit Load factor K_L
    k_l = 0.5 + 0.4 * np.sin(2.0 * np.pi * (t - 14.0) / 24.0) + rng.normal(0, 0.05, size=n_steps)
    k_l = np.clip(k_l, 0.2, 1.4).astype(np.float32)

    # 3. Top-Oil Temperature Rise (IEEE C57.91 Clause 7)
    delta_to_r = 45.0  # rated top-oil rise
    r_ratio = 5.0      # ratio of load losses to no-load losses
    n_exp = 0.8        # oil exponent
    tau_to = 2.5       # time constant in hours

    delta_to = np.zeros(n_steps, dtype=np.float32)
    delta_to[0] = 30.0

    for step in range(1, n_steps):
        ult_rise = delta_to_r * (((k_l[step] ** 2) * r_ratio + 1.0) / (r_ratio + 1.0)) ** n_exp
        delta_to[step] = delta_to[step - 1] + (dt_hours / tau_to) * (ult_rise - delta_to[step - 1])

    theta_o = t_amb + delta_to

    # 4. Winding Hot-Spot Temperature (HST)
    delta_h_r = 25.0   # rated hot-spot to top-oil gradient
    m_exp = 0.8        # winding exponent
    delta_h = delta_h_r * (k_l ** (2.0 * m_exp))
    theta_h = theta_o + delta_h

    # 5. Arrhenius Relative Aging Acceleration Factor V (IEEE C57.91 Eq. 1 / Clause 5)
    # E_A / R = 15,000 K, T_ref = 110 deg C = 383.15 K
    aging_factor_v = np.exp(15000.0 / 383.15 - 15000.0 / (theta_h + 273.15))

    start_time = datetime(2024, 1, 1, 0, 0, 0)
    dates = [start_time + timedelta(hours=i) for i in range(n_steps)]
    df = pd.DataFrame({
        "timestamp": dates,
        "T_amb": t_amb,
        "K_L": k_l,
        "Theta_O": theta_o,
        "Theta_H": theta_h,
        "aging_factor_V": aging_factor_v,
    })

    return {
        "t_amb": t_amb,
        "k_l": k_l,
        "theta_o": theta_o,
        "theta_h": theta_h,
        "aging_factor_v": aging_factor_v,
        "dataframe": df,
    }


@pytest.fixture
def synthetic_transformer_telemetry() -> Dict[str, Any]:
    """Fixture providing IEEE Std C57.91-2011 physical transformer telemetry."""
    return generate_transformer_telemetry(n_steps=500, dt_hours=1.0, seed=42)


# ==============================================================================
# 4. Micro DataLoaders Fixture for Fast In-Memory Training
# ==============================================================================

def create_sliding_windows(
    data: np.ndarray,
    seq_len: int = 32,
    pred_len: int = 16,
    stride: int = 2,
    target_channel: int = -1,
    multivariate_output: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Slices a 2D numpy array into sliding window input/target tensors."""
    total_len = len(data)
    needed = seq_len + pred_len
    x_list, y_list = [], []
    for start in range(0, total_len - needed + 1, stride):
        end_in = start + seq_len
        end_out = end_in + pred_len
        x_window = data[start:end_in]
        if multivariate_output:
            y_window = data[end_in:end_out]
        else:
            if target_channel == -1:
                y_window = data[end_in:end_out, -1:]
            else:
                y_window = data[end_in:end_out, target_channel : target_channel + 1]
        x_list.append(x_window)
        y_list.append(y_window)

    x_arr = np.array(x_list, dtype=np.float32)
    y_arr = np.array(y_list, dtype=np.float32)
    return torch.from_numpy(x_arr), torch.from_numpy(y_arr)


@pytest.fixture
def micro_dataloaders(synthetic_ett_multivariate_series: np.ndarray) -> Dict[str, DataLoader]:
    """
    Creates lightweight DataLoaders with N=64 samples, batch_size=8 (8 batches/epoch).
    Enables complete multi-epoch training passes in < 0.1s on CPU.
    """
    series = synthetic_ett_multivariate_series
    x, y = create_sliding_windows(series, seq_len=32, pred_len=16, stride=4, target_channel=-1)

    n_samples = min(len(x), 64)
    x = x[:n_samples]
    y = y[:n_samples]

    n_train = int(n_samples * 0.6)
    n_val = int(n_samples * 0.2)

    train_ds = TensorDataset(x[:n_train], y[:n_train])
    val_ds = TensorDataset(x[n_train : n_train + n_val], y[n_train : n_train + n_val])
    test_ds = TensorDataset(x[n_train + n_val :], y[n_train + n_val :])

    return {
        "train": DataLoader(train_ds, batch_size=8, shuffle=True),
        "val": DataLoader(val_ds, batch_size=8, shuffle=False),
        "test": DataLoader(test_ds, batch_size=8, shuffle=False),
    }


# ==============================================================================
# 5. Synthetic Kaggle Execution Log Fixtures
# ==============================================================================

@pytest.fixture
def mock_kaggle_results_dir(tmp_path: Path) -> Path:
    """
    Creates a temporary directory populated with synthetic execution logs conforming
    strictly to the dual-GPU Kaggle runner schema.
    
    Includes:
      - results_benchmark.csv (10 models x 4 horizons x 5 seeds)
      - EDGE_PROFILE.csv (Hardware profiling metrics)
      - ABLATION_RESULTS.csv (Component ablations)
      - pso_convergence.json (CLPSO vs standard PSO history)
      - predictions/ (Sample NPZ prediction arrays)
    """
    base_dir = tmp_path / "results" / "kaggle_runs"
    base_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = base_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    models = [
        "PSO_TCWavKAN",
        "TCWavKAN_NoPSO",
        "TCWavKAN_RandomSearch",
        "iTransformer",
        "ModernTCN",
        "FEDformer",
        "PatchTST",
        "TimeKAN",
        "NLinear",
        "DLinear",
        "Thermal_ODE",
    ]
    horizons = [96, 192, 336, 720]
    seeds = [2024, 2025, 2026, 2027, 2028]
    datasets = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]

    rows = []
    rng = np.random.RandomState(42)
    for ds in datasets:
        for model in models:
            base_mse = 0.35 if model == "PSO_TCWavKAN" else 0.42
            for h in horizons:
                for s in seeds:
                    mse = base_mse + (h / 1000.0) * 0.1 + rng.normal(0, 0.01)
                    mae = np.sqrt(mse) * 0.8 + rng.normal(0, 0.005)
                    rows.append({
                        "dataset": ds,
                        "model": model,
                        "horizon": h,
                        "seed": s,
                        "mse": round(float(mse), 5),
                        "mae": round(float(mae), 5),
                        "run_time_sec": round(float(12.5 + rng.uniform(0, 3)), 2),
                    })

    df_bench = pd.DataFrame(rows)
    df_bench.to_csv(base_dir / "results_benchmark.csv", index=False)

    # Edge profile CSV
    edge_rows = [
        {"model": "PSO_TCWavKAN", "static_weight_mb": 1.25, "peak_infer_vram_mb": 42.5, "peak_train_vram_mb": 312.0, "cuda_latency_ms": 3.8, "cpu_latency_ms": 14.2},
        {"model": "DLinear", "static_weight_mb": 0.08, "peak_infer_vram_mb": 1.5, "peak_train_vram_mb": 48.0, "cuda_latency_ms": 0.9, "cpu_latency_ms": 2.1},
        {"model": "NLinear", "static_weight_mb": 0.08, "peak_infer_vram_mb": 1.5, "peak_train_vram_mb": 48.0, "cuda_latency_ms": 0.9, "cpu_latency_ms": 2.2},
        {"model": "iTransformer", "static_weight_mb": 3.40, "peak_infer_vram_mb": 85.0, "peak_train_vram_mb": 520.0, "cuda_latency_ms": 6.5, "cpu_latency_ms": 28.4},
        {"model": "PatchTST", "static_weight_mb": 2.80, "peak_infer_vram_mb": 72.0, "peak_train_vram_mb": 480.0, "cuda_latency_ms": 5.8, "cpu_latency_ms": 24.1},
    ]
    df_edge = pd.DataFrame(edge_rows)
    df_edge.to_csv(base_dir / "EDGE_PROFILE.csv", index=False)

    # Ablation results CSV
    ablation_rows = [
        {"configuration": "Full PSO-TCWavKAN", "mse": 0.362, "mae": 0.384, "grid_updates": 18},
        {"configuration": "w/o CLPSO (Default Structural)", "mse": 0.415, "mae": 0.420, "grid_updates": 18},
        {"configuration": "w/o Morlet WavKAN (Spline-KAN)", "mse": 0.448, "mae": 0.445, "grid_updates": 18},
        {"configuration": "w/o RevIN Normalization", "mse": 0.512, "mae": 0.490, "grid_updates": 18},
        {"configuration": "w/o Dual FFT Projection Head", "mse": 0.395, "mae": 0.410, "grid_updates": 18},
        {"configuration": "w/o Instance Adaptive Router", "mse": 0.408, "mae": 0.418, "grid_updates": 18},
        {"configuration": "w/o IEEE C57.91 Physics Loss", "mse": 0.375, "mae": 0.392, "grid_updates": 18},
    ]
    df_ablation = pd.DataFrame(ablation_rows)
    df_ablation.to_csv(base_dir / "ABLATION_RESULTS.csv", index=False)

    # PSO convergence JSON
    pso_log = {
        "generations": list(range(1, 11)),
        "clpso_gbest": [0.450, 0.420, 0.395, 0.382, 0.374, 0.368, 0.364, 0.362, 0.361, 0.360],
        "clpso_diversity": [0.35, 0.31, 0.28, 0.24, 0.21, 0.19, 0.17, 0.15, 0.14, 0.13],
        "std_pso_gbest": [0.455, 0.435, 0.410, 0.405, 0.405, 0.404, 0.404, 0.404, 0.404, 0.404],
        "std_pso_diversity": [0.35, 0.22, 0.12, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.000],
    }
    (base_dir / "pso_convergence.json").write_text(json.dumps(pso_log, indent=2), encoding="utf-8")

    # Sample NPZ prediction array
    np.savez_compressed(
        pred_dir / "pso_tcwavkan_etth1_96_96.npz",
        preds=rng.normal(0, 1, size=(32, 96, 1)).astype(np.float32),
        trues=rng.normal(0, 1, size=(32, 96, 1)).astype(np.float32),
    )

    return base_dir


# ==============================================================================
# 6. Physical Utility Functions for Tests
# ==============================================================================

def compute_arrhenius_aging(
    theta_h_celsius: Union[float, np.ndarray, torch.Tensor],
    b: float = 15000.0,
) -> Any:
    """
    Computes the Relative Insulation Aging Acceleration Factor V according to
    IEC 60076-7 / IEEE Std C57.91:
      V = exp( B / 383.15 - B / (Theta_H + 273.15) )
    Supports standard canonical rate B = 15,000 K (124.7 kJ/mol) and unified
    Arrhenius rate B = E_A / R = 13,350 K (activation energy E_A approx 111 kJ/mol, T_ref = 110 deg C).
    At Theta_H = 110 deg C (383.15 K), V = 1.0000 strictly for any value of B.
    """
    if isinstance(theta_h_celsius, torch.Tensor):
        return torch.exp(b / 383.15 - b / (theta_h_celsius + 273.15))
    return np.exp(b / 383.15 - b / (np.asarray(theta_h_celsius) + 273.15))
