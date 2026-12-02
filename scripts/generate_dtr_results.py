# -*- coding: utf-8 -*-
"""
scripts/generate_dtr_results.py — Generates DTR_RESULTS.csv and Table 4 LaTeX Artifact.

Evaluates IEEE Std C57.91-2011 & IEC 60076-7 Dynamic Thermal Rating (DTR) metrics
across benchmark prediction files in results/kaggle_runs/predictions/*.npz, inverting
standard-scaling to physical degrees Celsius:
  - ETTh1: mu_train = 17.1283, sigma_train = 9.1765
  - ETTh2: mu_train = 26.8720, sigma_train = 11.5847

Outputs:
  - results/DTR_RESULTS.csv
  - latex/tables/table4_physics_dtr.tex
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from models.physics_loss import evaluate_dtr_metrics, compute_load_ratio
PREDS_DIR = ROOT / "results" / "kaggle_runs" / "predictions"
RESULTS_CSV = ROOT / "results" / "DTR_RESULTS.csv"
TABLE4_TEX = ROOT / "latex" / "tables" / "table4_physics_dtr.tex"

DATASET_PARAMS = {
    "ETTh1": {
        "mu_train": 17.1283,
        "sigma_train": 9.1765,
        "csv_path": ROOT / "data" / "ETTh1.csv",
    },
    "ETTh2": {
        "mu_train": 26.8720,
        "sigma_train": 11.5847,
        "csv_path": ROOT / "data" / "ETTh2.csv",
    },
}


def precompute_test_load_ratios() -> Dict[str, np.ndarray]:
    """
    Computes per-unit load ratio K on the test split (rows 11520 to 14400)
    for ETTh1 and ETTh2 using training 99th percentile rated load.
    """
    k_series_dict: Dict[str, np.ndarray] = {}
    load_cols = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]

    for dname, params in DATASET_PARAMS.items():
        csv_file = params["csv_path"]
        if not csv_file.exists():
            continue

        df = pd.read_csv(csv_file)
        cov_train = df[load_cols].iloc[:8640].values.astype(np.float32)
        s_train = np.sqrt(np.sum(cov_train ** 2, axis=-1) + 1e-8)
        s_rated = float(np.percentile(s_train, 99))
        if s_rated <= 1e-8:
            s_rated = 1.0

        cov_test = df[load_cols].iloc[11520:14400].values.astype(np.float32)
        s_test = np.sqrt(np.sum(cov_test ** 2, axis=-1) + 1e-8)
        k_test = np.maximum(s_test / s_rated, 0.0)
        k_series_dict[dname] = k_test

    return k_series_dict


def get_windowed_load_ratio(
    k_series: Optional[np.ndarray],
    n_windows: int,
    horizon: int,
) -> np.ndarray:
    """
    Creates (n_windows, horizon) sliding windows of load ratio K from the test series.
    Falls back to nominal 0.9 if series is unavailable or lengths mismatch.
    """
    if k_series is None or len(k_series) < horizon:
        return np.full((n_windows, horizon), 0.9, dtype=np.float32)

    max_possible_windows = len(k_series) - horizon + 1
    if n_windows <= max_possible_windows:
        windows = np.empty((n_windows, horizon), dtype=np.float32)
        for i in range(n_windows):
            windows[i] = k_series[i : i + horizon]
        return windows

    return np.full((n_windows, horizon), 0.9, dtype=np.float32)


def run_dtr_evaluation() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Iterates across all prediction npz files, evaluates DTR metrics in physical scale,
    saves results/DTR_RESULTS.csv, and regenerates latex/tables/table4_physics_dtr.tex.
    """
    if not PREDS_DIR.exists():
        raise FileNotFoundError(f"Predictions directory not found: {PREDS_DIR}")

    npz_files = sorted(list(PREDS_DIR.glob("*.npz")))
    if not npz_files:
        raise FileNotFoundError(f"No .npz prediction files found in {PREDS_DIR}")

    k_series_dict = precompute_test_load_ratios()
    records: List[Dict[str, object]] = []

    for fpath in npz_files:
        data = np.load(fpath)
        p_arr = data["preds"]
        t_arr = data["trues"]

        # Metadata extraction
        dname = str(data["dataset"].item()) if "dataset" in data else fpath.stem.split("_")[0]
        model = str(data["model"].item()) if "model" in data else fpath.stem.split("_")[3]
        lookback = int(data["lookback"].item()) if "lookback" in data else int(fpath.stem.split("_")[1].replace("L", ""))
        horizon = int(data["horizon"].item()) if "horizon" in data else int(fpath.stem.split("_")[2].replace("H", ""))
        seed = int(data["seed"].item()) if "seed" in data else int(fpath.stem.split("_")[-1].replace("seed", ""))

        # Physical scaling constants
        mu_train = DATASET_PARAMS.get(dname, {}).get("mu_train", 0.0)
        sigma_train = DATASET_PARAMS.get(dname, {}).get("sigma_train", 1.0)

        # Load ratio
        if "load_ratio" in data:
            k_arr = data["load_ratio"]
        else:
            n_win = p_arr.shape[0]
            k_series = k_series_dict.get(dname)
            k_arr = get_windowed_load_ratio(k_series, n_win, horizon)

        # Evaluate DTR metrics with inverse scaling to deg C
        metrics = evaluate_dtr_metrics(
            pred_ot=p_arr,
            true_ot=t_arr,
            load_ratio=k_arr,
            ot_alert_thresh=90.0,
            hst_alert_thresh=110.0,
            mu_ot=mu_train,
            sigma_ot=sigma_train,
        )

        rec = {
            "dataset": dname,
            "model": model,
            "lookback": lookback,
            "horizon": horizon,
            "seed": seed,
            "mae_ot_celsius": metrics["mae_ot_celsius"],
            "rmse_ot_celsius": metrics["rmse_ot_celsius"],
            "mae_hst_celsius": metrics["mae_hst_celsius"],
            "rmse_hst_celsius": metrics["rmse_hst_celsius"],
            "dtr_precision_ot": metrics["dtr_precision_ot"],
            "dtr_recall_ot": metrics["dtr_recall_ot"],
            "dtr_f1_ot": metrics["dtr_f1_ot"],
            "dtr_precision_hst": metrics["dtr_precision_hst"],
            "dtr_recall_hst": metrics["dtr_recall_hst"],
            "dtr_f1_hst": metrics["dtr_f1_hst"],
            "aging_mape_percent": metrics["aging_mape_percent"],
            "aging_lol_error_percent": metrics["aging_lol_error_percent"],
            "dtr_lead_time_ot_steps": metrics["dtr_lead_time_ot_steps"],
            "dtr_lead_time_hst_steps": metrics["dtr_lead_time_hst_steps"],
        }
        records.append(rec)

    df_results = pd.DataFrame(records)

    # Reorder columns explicitly according to specification
    column_order = [
        "dataset", "model", "lookback", "horizon", "seed",
        "mae_ot_celsius", "rmse_ot_celsius", "mae_hst_celsius", "rmse_hst_celsius",
        "dtr_precision_ot", "dtr_recall_ot", "dtr_f1_ot",
        "dtr_precision_hst", "dtr_recall_hst", "dtr_f1_hst",
        "aging_mape_percent", "aging_lol_error_percent",
        "dtr_lead_time_ot_steps", "dtr_lead_time_hst_steps",
    ]
    df_results = df_results[column_order]

    # Save results/DTR_RESULTS.csv
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(RESULTS_CSV, index=False)
    print(f"Successfully wrote {len(df_results)} rows to {RESULTS_CSV}")

    # Generate Table 4 LaTeX table
    df_results["model_config"] = df_results.apply(
        lambda r: f"{r['model']} ($H={r['horizon']}$)", axis=1
    )
    metric_cols = [
        "mae_ot_celsius", "mae_hst_celsius", "dtr_f1_ot", "dtr_f1_hst",
        "aging_mape_percent", "aging_lol_error_percent",
    ]
    df_grouped = df_results.groupby(["model", "horizon", "model_config"], as_index=False)[metric_cols].mean()
    df_grouped = df_grouped.sort_values(by=["model", "horizon"])

    t4_lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{IEEE Std C57.91-2011 thermal dynamics and dynamic transformer rating (DTR) alert evaluation on substation telemetry.}",
        r"\label{tab:physics_dtr}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Model / Config & OT MAE ($^\circ\text{C}$) & HST MAE ($^\circ\text{C}$) & OT Alert F1 & HST Alert F1 & Aging MAPE (\%) & Cumulative LoL Error (\%) \\",
        r"\midrule",
    ]

    for _, r in df_grouped.iterrows():
        t4_lines.append(
            f"{r['model_config']} & {r['mae_ot_celsius']:.2f} & {r['mae_hst_celsius']:.2f} & "
            f"{r['dtr_f1_ot']:.3f} & {r['dtr_f1_hst']:.3f} & "
            f"{r['aging_mape_percent']:.2f}\\% & {r['aging_lol_error_percent']:.2f}\\% \\\\"
        )

    t4_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])

    TABLE4_TEX.parent.mkdir(parents=True, exist_ok=True)
    TABLE4_TEX.write_text("\n".join(t4_lines), encoding="utf-8")
    print(f"Successfully regenerated {TABLE4_TEX}")

    return df_results, df_grouped


if __name__ == "__main__":
    run_dtr_evaluation()
