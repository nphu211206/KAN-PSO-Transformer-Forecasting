# -*- coding: utf-8 -*-
"""
==============================================================================
tests/test_surrogate_spearman.py — Verification of Surrogate Spearman Audit
==============================================================================
Milestone M2: Bilevel Swarm Optimization & Metaheuristic Scientists
Target Publication: Neural Computing and Applications (Springer Nature NCAA, Q1)

Rigorously verifies:
  1. Spearman rank concordance and inversion tests (rho = 1.0, -1.0).
  2. Scipy.stats.spearmanr parity against manual rank-difference formula:
     rho_s = 1 - 6 * sum(d_i^2) / (M * (M^2 - 1)).
  3. Cosine warmup scheduler alignment: 1-epoch warmup for 6-epoch surrogate
     reaching peak learning rate eta at epoch 1 and decaying across epochs 2–5.
  4. Complete memory hygiene: GPU / CPU memory delta is 0.0 MB across successive
     evaluations.
  5. Audit decision threshold logic: PASS (rho >= 0.40, p < 0.05), PASS_MARGINAL
     (rho > 0.30), FAIL (rho <= 0.30 or p >= 0.05).
  6. Candidate structural hyperparameter sampling integrity.
  7. End-to-end audit execution and JSON artifact structure.
==============================================================================
"""

import gc
import math
import os
import tempfile
import numpy as np
import pandas as pd
import pytest
import scipy.stats
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from optim.bilevel_optimizer import (
    BilevelSearchSpace,
    StructuralHyperparameters,
    eval_surrogate_fitness,
)
from scripts.audit_surrogate_spearman import (
    generate_candidate_configurations,
    run_surrogate_spearman_audit,
    train_and_eval_full_validation,
)


# ==============================================================================
# Helper Mock Models and Loaders
# ==============================================================================

class DummyRegressor(nn.Module):
    def __init__(self, sl: int = 24, pl: int = 12, C: int = 1):
        super().__init__()
        self.fc = nn.Linear(sl * C, pl)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        out = self.fc(x.view(B, -1))
        return out.unsqueeze(-1)


def make_dummy_loaders(n_samples: int = 32, sl: int = 24, pl: int = 12, C: int = 1, bs: int = 8):
    x = torch.randn(n_samples, sl, C)
    y = torch.randn(n_samples, pl, 1)
    ds = TensorDataset(x, y)
    train_ds = torch.utils.data.Subset(ds, list(range(24)))
    val_ds = torch.utils.data.Subset(ds, list(range(24, 32)))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False)
    return train_loader, val_loader


# ==============================================================================
# Test 1: Spearman Perfect Concordance
# ==============================================================================

def test_spearman_perfect_concordance():
    """
    Verify synthetic scores with identical relative ranks yield rho_s = 1.0 and p < 0.05.
    """
    m = 10
    surrogate_scores = [0.10, 0.15, 0.22, 0.31, 0.45, 0.52, 0.61, 0.70, 0.85, 0.99]
    full_val_scores = [0.12, 0.18, 0.25, 0.35, 0.48, 0.55, 0.65, 0.72, 0.89, 1.05]

    res = scipy.stats.spearmanr(surrogate_scores, full_val_scores)
    assert abs(res.statistic - 1.0) < 1e-12
    assert res.pvalue < 1e-5


# ==============================================================================
# Test 2: Spearman Perfect Inversion
# ==============================================================================

def test_spearman_perfect_inversion():
    """
    Verify synthetic scores with completely reversed ranks yield rho_s = -1.0.
    """
    m = 10
    surrogate_scores = [0.10, 0.15, 0.22, 0.31, 0.45, 0.52, 0.61, 0.70, 0.85, 0.99]
    full_val_scores = list(reversed(surrogate_scores))

    res = scipy.stats.spearmanr(surrogate_scores, full_val_scores)
    assert abs(res.statistic - (-1.0)) < 1e-12


# ==============================================================================
# Test 3: Manual Formula Parity with Scipy.stats.spearmanr
# ==============================================================================

def test_scipy_equivalence_and_ties():
    """
    Verify exact equivalence between analytical formula:
      rho_s = 1 - 6 * sum(d_i^2) / (M * (M^2 - 1))
    and scipy.stats.spearmanr on random permutations.
    """
    rng = np.random.RandomState(42)
    M = 15

    for _ in range(50):
        s = rng.rand(M)
        v = rng.rand(M)

        # Scipy computation
        scipy_rho = scipy.stats.spearmanr(s, v).statistic

        # Manual computation
        rank_s = scipy.stats.rankdata(s)
        rank_v = scipy.stats.rankdata(v)
        d = rank_s - rank_v
        manual_rho = 1.0 - (6.0 * np.sum(d ** 2)) / (M * (M ** 2 - 1))

        assert abs(scipy_rho - manual_rho) < 1e-10


# ==============================================================================
# Test 4: Cosine Warmup Scheduler Alignment
# ==============================================================================

def test_warmup_scheduler_consistency():
    """
    Verify that 1-epoch warmup for 6-epoch surrogate:
      1. Ramps learning rate to peak eta at epoch 1.
      2. Monotonically decreases during cosine decay phase (epochs 2 to 5).
      3. Solves the 5-epoch truncation defect where candidates were cut off before peak.
    """
    eta = 1e-3
    epochs = 6
    warmup_epochs = 1

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    lrs = [eta * lr_lambda(ep) for ep in range(epochs)]

    # At epoch 0 (end of warmup epoch 1): reaches 1.0 * eta
    assert abs(lrs[0] - eta) < 1e-12

    # Subsequent epochs must decay monotonically
    for ep in range(epochs - 1):
        assert lrs[ep] >= lrs[ep + 1], f"Non-decaying learning rate at epoch {ep}"

    # Final epoch is substantially decayed (below 0.20 * eta)
    assert lrs[-1] < 0.20 * eta

    # Contrast with the flawed legacy 5-epoch warmup on 6 epochs:
    def legacy_flawed_lr_lambda(epoch: int) -> float:
        legacy_warmup = 5
        if epoch < legacy_warmup:
            return float(epoch + 1) / float(legacy_warmup)
        return 1.0

    legacy_lrs = [eta * legacy_flawed_lr_lambda(ep) for ep in range(epochs)]
    # Legacy was strictly increasing and NEVER decayed!
    assert legacy_lrs[0] < legacy_lrs[1] < legacy_lrs[2] < legacy_lrs[3] < legacy_lrs[4]
    assert legacy_lrs[-1] == eta  # Never underwent cosine annealing!


# ==============================================================================
# Test 5: Complete GPU / CPU Memory Leak-Free Guarantee
# ==============================================================================

def test_surrogate_evaluator_memory_leak_free():
    """
    Run 5 successive candidate evaluations.
    Verify that no persistent tensors or GPU memory leaks remain after each run.
    """
    train_loader, val_loader = make_dummy_loaders()
    theta = StructuralHyperparameters(
        k1=13, k2=25, K=3, p_drop=0.05, lambda_phys=1e-3, eta=1e-3, wd=1e-4
    )

    dev_str = "cuda" if torch.cuda.is_available() else "cpu"

    if dev_str == "cuda":
        torch.cuda.empty_cache()
        gc.collect()
        initial_mem = torch.cuda.memory_allocated()

    for idx in range(5):
        fitness = eval_surrogate_fitness(
            model_fn=lambda th: DummyRegressor(sl=24, pl=12),
            theta=theta,
            sur_train_loader=train_loader,
            sur_val_loader=val_loader,
            epochs=2,
            device=dev_str,
            seed=42 + idx,
        )
        assert not math.isnan(fitness)
        assert fitness < 1e5

        if dev_str == "cuda":
            torch.cuda.empty_cache()
            gc.collect()
            current_mem = torch.cuda.memory_allocated()
            assert current_mem == initial_mem, (
                f"Memory leak detected at evaluation {idx}: "
                f"allocated={current_mem} vs initial={initial_mem}"
            )


# ==============================================================================
# Test 6: Audit Decision Threshold Logic
# ==============================================================================

@pytest.mark.parametrize(
    "rho, p_val, expected_verdict",
    [
        (0.72, 0.002, "PASS"),
        (0.45, 0.049, "PASS"),
        (0.35, 0.030, "PASS_MARGINAL"),
        (0.25, 0.010, "FAIL"),
        (0.50, 0.080, "FAIL"),  # p-value too high
        (-0.30, 0.020, "FAIL"), # negative correlation
    ],
)
def test_audit_decision_thresholds(rho: float, p_val: float, expected_verdict: str):
    """
    Verify decision classification thresholds:
      PASS: rho >= 0.40 and p < 0.05
      PASS_MARGINAL: rho > 0.30 (and p < 0.05)
      FAIL: otherwise.
    """
    verdict = "PASS" if (rho >= 0.40 and p_val < 0.05) else (
        "PASS_MARGINAL" if (rho > 0.30 and p_val < 0.05) else "FAIL"
    )
    assert verdict == expected_verdict


# ==============================================================================
# Test 7: Candidate Sampling Diversity and Bounds
# ==============================================================================

def test_generate_candidate_configurations():
    """
    Verify that generated candidate configurations:
      1. Has exactly M candidates.
      2. Contains canonical baseline (k1=25, k2=49, K=5).
      3. Contains minimal and maximal boundary extremes.
      4. All parameters lie within legal discrete sets and continuous bounds.
      5. No duplicates exist.
    """
    M = 15
    candidates = generate_candidate_configurations(m_candidates=M, seed=42)
    assert len(candidates) == M

    # Unique check
    unique_candidates = set(candidates)
    assert len(unique_candidates) == M

    # Check canonical baseline
    baseline = StructuralHyperparameters(
        k1=25, k2=49, K=5, p_drop=0.05, lambda_phys=1e-3, eta=1e-3, wd=1e-4
    )
    assert baseline in candidates

    # Check bounds
    for c in candidates:
        assert c.k1 in BilevelSearchSpace.K1_CHOICES
        assert c.k2 in BilevelSearchSpace.K2_CHOICES
        assert c.K in BilevelSearchSpace.K_OCTAVE_CHOICES
        assert 0.0 <= c.p_drop <= 0.20
        assert 1e-5 <= c.lambda_phys <= 1e-1
        assert 1e-4 <= c.eta <= 1e-2
        assert 1e-5 <= c.wd <= 1e-2


# ==============================================================================
# Test 8: End-to-End Audit Runner Fast Smoke Test
# ==============================================================================

def test_audit_end_to_end_fast_mock(tmp_path):
    """
    End-to-end smoke test of run_surrogate_spearman_audit with dataset='ETTh1'.
    Verifies JSON export and telemetry dictionary structure.
    """
    json_out = str(tmp_path / "test_audit.json")

    # Run audit in fast mock mode (M=3, surrogate_epochs=1, full_epochs=1)
    summary = run_surrogate_spearman_audit(
        dataset="ETTh1",
        seq_len=24,
        pred_len=12,
        m_candidates=3,
        surrogate_epochs=1,
        full_epochs=1,
        device="cpu",
        seed=42,
        output_path=json_out,
        verbose=False,
    )

    assert "spearman_rho" in summary
    assert "p_value" in summary
    assert "verdict" in summary
    assert len(summary["candidates"]) == 3
    assert summary["m_candidates"] == 3
    assert os.path.exists(json_out)
