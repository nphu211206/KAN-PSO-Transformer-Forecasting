# -*- coding: utf-8 -*-
"""
==============================================================================
scripts/audit_surrogate_spearman.py — Surrogate Spearman Rank Correlation Audit
==============================================================================
Milestone M2: Bilevel Swarm Optimization & Metaheuristic Scientists
Target Publication: Neural Computing and Applications (Springer Nature NCAA, Q1)

Empirically validates monotonic rank consistency between lightweight surrogate
validation MSE (6 epochs on contiguous trailing proxy) and full validation MSE
(25 epochs on official validation partition) across M in [10, 20] structural
hyperparameter configurations theta.

Mathematical Principle:
  Rank consistency: rho_s = 1 - 6 sum(d_i^2) / (M * (M^2 - 1))
  Acceptance threshold: rho_s > 0.40 and p < 0.05.
==============================================================================
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.pso_tcwavkan import PSOTCWavKAN
from optim.bilevel_optimizer import (
    BilevelSearchSpace,
    StructuralHyperparameters,
    build_tcwavkan_from_theta,
    eval_surrogate_fitness,
)
from optim.surrogate_split import make_surrogate_dataloaders
from pipeline.dataset import build_dataloaders, resolve_data_paths


# ==============================================================================
# 1. Candidate Hyperparameter Sampling
# ==============================================================================

def generate_candidate_configurations(
    m_candidates: int = 15,
    seed: int = 42,
) -> List[StructuralHyperparameters]:
    """
    Generates M diverse structural hyperparameter configurations theta spanning
    the discrete-continuous design space.
    Includes canonical baseline, boundary extremes, and uniform hypercube samples.
    """
    rng = np.random.RandomState(seed)
    candidates: List[StructuralHyperparameters] = []

    # 1. Canonical baseline
    candidates.append(
        StructuralHyperparameters(
            k1=25, k2=49, K=5, p_drop=0.05, lambda_phys=1e-3, eta=1e-3, wd=1e-4
        )
    )

    # 2. Minimal capacity boundary
    candidates.append(
        StructuralHyperparameters(
            k1=13, k2=25, K=3, p_drop=0.0, lambda_phys=1e-5, eta=1e-4, wd=1e-5
        )
    )

    # 3. Maximal capacity boundary
    candidates.append(
        StructuralHyperparameters(
            k1=37, k2=73, K=6, p_drop=0.20, lambda_phys=1e-1, eta=1e-2, wd=1e-2
        )
    )

    # 4. Fill remainder with stratified / uniform samples in [0, 1]^7
    while len(candidates) < m_candidates:
        x = BilevelSearchSpace.sample_uniform(rng)
        theta = BilevelSearchSpace.decode(x)
        # Avoid duplicate configurations
        if theta not in candidates:
            candidates.append(theta)

    return candidates[:m_candidates]


# ==============================================================================
# 2. Full Validation Trainer
# ==============================================================================

def train_and_eval_full_validation(
    theta: StructuralHyperparameters,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 25,
    device: str = "cuda",
    seed: int = 42,
    warmup_epochs: int = 5,
    seq_len: int = 96,
    pred_len: int = 96,
    num_features: int = 7,
) -> float:
    """
    Trains candidate architecture for full epoch budget and evaluates official validation MSE.
    """
    dev = torch.device(device if torch.cuda.is_available() and "cuda" in device else "cpu")

    # Deterministic seeding
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = build_tcwavkan_from_theta(
        theta=theta,
        sl=seq_len,
        pl=pred_len,
        d_model=32,
        n_layers=2,
        num_features=num_features,
    ).to(dev)

    lr = theta.eta
    wd = theta.wd
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    warmup_ep = min(warmup_epochs, max(1, epochs // 3))
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_ep:
            return float(epoch + 1) / float(max(1, warmup_ep))
        progress = float(epoch - warmup_ep) / float(max(1, epochs - warmup_ep))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # Training loop
    for epoch in range(epochs):
        model.train()
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(dev), y_b.to(dev)
            optimizer.zero_grad()
            pred = model(x_b)
            if pred.shape != y_b.shape:
                if pred.ndim == 3 and y_b.ndim == 3 and pred.shape[-1] != y_b.shape[-1]:
                    pred = pred[:, :, -1:]
                elif pred.ndim == 2 and y_b.ndim == 3 and y_b.shape[-1] == 1:
                    pred = pred.unsqueeze(-1)
                elif pred.ndim == 3 and y_b.ndim == 2:
                    pred = pred.squeeze(-1)
            loss = F.mse_loss(pred, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

    # Official validation evaluation
    model.eval()
    total_sse = 0.0
    total_elements = 0
    with torch.no_grad():
        for x_b, y_b in val_loader:
            x_b, y_b = x_b.to(dev), y_b.to(dev)
            pred = model(x_b)
            if pred.shape != y_b.shape:
                if pred.ndim == 3 and y_b.ndim == 3 and pred.shape[-1] != y_b.shape[-1]:
                    pred = pred[:, :, -1:]
                elif pred.ndim == 2 and y_b.ndim == 3 and y_b.shape[-1] == 1:
                    pred = pred.unsqueeze(-1)
                elif pred.ndim == 3 and y_b.ndim == 2:
                    pred = pred.squeeze(-1)
            total_sse += F.mse_loss(pred, y_b, reduction="sum").item()
            total_elements += y_b.numel()

    fitness = total_sse / max(1, total_elements)
    if math.isnan(fitness) or math.isinf(fitness):
        fitness = 1e6

    del model, optimizer, scheduler
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return float(fitness)


# ==============================================================================
# 3. Main Spearman Audit Routine
# ==============================================================================

def run_surrogate_spearman_audit(
    dataset: str = "ETTh1",
    seq_len: int = 96,
    pred_len: int = 96,
    m_candidates: int = 15,
    surrogate_epochs: int = 6,
    full_epochs: int = 25,
    device: str = "cuda",
    seed: int = 42,
    output_path: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Executes the complete surrogate Spearman rank correlation audit.
    """
    print("=" * 80)
    print(f"SURROGATE SPEARMAN RANK CORRELATION AUDIT")
    print(f"Dataset: {dataset} | Lookback: {seq_len} | Horizon: {pred_len}")
    print(f"Candidates M: {m_candidates} | Sur Epochs: {surrogate_epochs} | Full Epochs: {full_epochs}")
    print(f"Device: {device} | Seed: {seed}")
    print("=" * 80)

    # 1. Build DataLoaders
    # Surrogate split (strictly from T_train trailing section)
    sur_train_loader, sur_val_loader, scaler, meta = make_surrogate_dataloaders(
        dataset_name=dataset,
        seq_len=seq_len,
        pred_len=pred_len,
        protocol="canonical_12_4_4",
        split_ratio=0.80,
        subsample_train_frac=0.50,  # Fast proxy throughput
        seed=seed,
    )

    # Full data split (train, official val, test)
    full_train_loader, official_val_loader, _, _ = build_dataloaders(
        dataset_name=dataset,
        seq_len=seq_len,
        pred_len=pred_len,
        protocol="canonical_12_4_4",
    )

    # Inspect number of features from loader batch
    sample_x, sample_y = next(iter(sur_train_loader))
    num_features = sample_x.shape[-1]

    # 2. Sample candidate configurations
    candidates = generate_candidate_configurations(m_candidates=m_candidates, seed=seed)

    surrogate_mses: List[float] = []
    full_val_mses: List[float] = []
    candidate_records: List[Dict[str, Any]] = []

    # 3. Evaluate each candidate across both regimes
    def model_fn_factory(th_dict: Dict[str, Any]) -> nn.Module:
        return build_tcwavkan_from_theta(
            theta=th_dict,
            sl=seq_len,
            pl=pred_len,
            d_model=32,
            n_layers=2,
            num_features=num_features,
        )

    for idx, theta in enumerate(candidates):
        cand_seed = seed + idx
        if verbose:
            print(f"[{idx+1:02d}/{m_candidates:02d}] Evaluating Candidate: {theta.to_dict()}")

        # A. Surrogate proxy evaluation (6 epochs)
        sur_mse = eval_surrogate_fitness(
            model_fn=model_fn_factory,
            theta=theta,
            sur_train_loader=sur_train_loader,
            sur_val_loader=sur_val_loader,
            epochs=surrogate_epochs,
            device=device,
            seed=cand_seed,
        )

        # B. Full validation evaluation (25 epochs)
        full_mse = train_and_eval_full_validation(
            theta=theta,
            train_loader=full_train_loader,
            val_loader=official_val_loader,
            epochs=full_epochs,
            device=device,
            seed=cand_seed,
            warmup_epochs=5,
            seq_len=seq_len,
            pred_len=pred_len,
            num_features=num_features,
        )

        surrogate_mses.append(sur_mse)
        full_val_mses.append(full_mse)

        if verbose:
            print(f"    --> Sur MSE ({surrogate_epochs}ep): {sur_mse:.6f} | Full Val MSE ({full_epochs}ep): {full_mse:.6f}")

    # 4. Statistical computations
    surrogate_ranks = scipy.stats.rankdata(surrogate_mses)
    full_val_ranks = scipy.stats.rankdata(full_val_mses)

    spearman_res = scipy.stats.spearmanr(surrogate_mses, full_val_mses)
    spearman_rho = float(spearman_res.statistic)
    p_value = float(spearman_res.pvalue)

    pearson_res = scipy.stats.pearsonr(surrogate_mses, full_val_mses)
    pearson_r = float(pearson_res.statistic)

    for idx, theta in enumerate(candidates):
        candidate_records.append({
            "candidate_id": idx + 1,
            "theta": theta.to_dict(),
            "surrogate_mse": float(surrogate_mses[idx]),
            "full_val_mse": float(full_val_mses[idx]),
            "rank_surrogate": int(surrogate_ranks[idx]),
            "rank_full": int(full_val_ranks[idx]),
        })

    # Decision criteria
    verdict = "PASS" if (spearman_rho >= 0.40 and p_value < 0.05) else (
        "PASS_MARGINAL" if spearman_rho > 0.30 else "FAIL"
    )

    audit_summary: Dict[str, Any] = {
        "audit_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset": dataset,
        "protocol": "canonical_12_4_4",
        "seq_len": seq_len,
        "pred_len": pred_len,
        "m_candidates": m_candidates,
        "surrogate_epochs": surrogate_epochs,
        "full_epochs": full_epochs,
        "spearman_rho": spearman_rho,
        "p_value": p_value,
        "pearson_r": pearson_r,
        "verdict": verdict,
        "thresholds": {"min_rho": 0.40, "max_p_value": 0.05},
        "candidates": candidate_records,
    }

    print("=" * 80)
    print("AUDIT RESULTS SUMMARY:")
    print(f"  Spearman Rank Correlation (rho_s): {spearman_rho:.4f}")
    print(f"  p-value:                          {p_value:.6e}")
    print(f"  Pearson Correlation (r):          {pearson_r:.4f}")
    print(f"  Verdict:                          {verdict}")
    print("=" * 80)

    # 5. Save results to JSON
    out_file = output_path or os.path.join("results", "surrogate_spearman_audit.json")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)
    print(f"Saved audit telemetry to: {out_file}")

    return audit_summary


# ==============================================================================
# 4. CLI Entry Point
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Surrogate Spearman Rank Correlation Audit")
    parser.add_argument("--dataset", type=str, default="ETTh1", help="Dataset name")
    parser.add_argument("--seq-len", type=int, default=96, help="Lookback length L")
    parser.add_argument("--pred-len", type=int, default=96, help="Prediction horizon H")
    parser.add_argument("--candidates", "-M", type=int, default=15, help="Number of candidate configurations")
    parser.add_argument("--sur-epochs", type=int, default=6, help="Surrogate training epochs")
    parser.add_argument("--full-epochs", type=int, default=25, help="Full validation training epochs")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=str, default="results/surrogate_spearman_audit.json")
    parser.add_argument("--fast", action="store_true", help="Fast smoke test mode (M=5, full_epochs=5)")

    args = parser.parse_args()

    m_cand = 5 if args.fast else args.candidates
    sur_ep = 2 if args.fast else args.sur_epochs
    full_ep = 4 if args.fast else args.full_epochs

    run_surrogate_spearman_audit(
        dataset=args.dataset,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        m_candidates=m_cand,
        surrogate_epochs=sur_ep,
        full_epochs=full_ep,
        device=args.device,
        seed=args.seed,
        output_path=args.output,
    )
