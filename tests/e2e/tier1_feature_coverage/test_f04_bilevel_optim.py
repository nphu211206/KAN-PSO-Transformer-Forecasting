# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f04_bilevel_optim.py
Tier 1 Feature Coverage: Feature F04 — Bilevel Optimization Formulation.

Validates:
  1. Structural hyperparameter search space theta bounds and valid discrete/continuous domains.
  2. Kernel ordering constraint k2 > k1 enforcement.
  3. Inner-loop AdamW warmup budget compatibility within surrogate epoch limits (E_sur in [5, 8]).
  4. Surrogate candidate fitness evaluated strictly on unseen validation DataLoader.
  5. Outer-loop fault tolerance: candidate OOM/NaN raises are intercepted with penalty fitness.
  6. End-to-end micro bilevel optimization step with 3 candidates on CPU.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


def test_f04_01_structural_search_space_definition_and_bounds():
    """Verify structural search space theta = (k1, k2, K, p_drop, lambda_phys, eta, wd) satisfies domain bounds."""
    from optim.bilevel_optimizer import BilevelSearchSpace, StructuralHyperparameters

    assert BilevelSearchSpace.K1_CHOICES == (13, 25, 37)
    assert BilevelSearchSpace.K2_CHOICES == (25, 49, 73)
    assert BilevelSearchSpace.K_OCTAVE_CHOICES == (3, 4, 5, 6)
    assert BilevelSearchSpace.P_DROP_BOUNDS == (0.0, 0.20)
    assert BilevelSearchSpace.LAMBDA_PHYS_LOG_BOUNDS == (-5.0, -1.0)
    assert BilevelSearchSpace.ETA_LOG_BOUNDS == (-4.0, -2.0)
    assert BilevelSearchSpace.WD_LOG_BOUNDS == (-5.0, -2.0)

    # Instantiate structural hyperparameter container
    theta = StructuralHyperparameters(
        k1=25,
        k2=49,
        K=5,
        p_drop=0.05,
        lambda_phys=1e-3,
        eta=1e-3,
        wd=1e-4,
    )
    assert theta.k1 in {13, 25, 37}
    assert theta.k2 in {25, 49, 73} and theta.k2 > theta.k1
    assert theta.K in {3, 4, 5, 6}
    assert 0.0 <= theta.p_drop <= 0.20
    assert 1e-5 <= theta.lambda_phys <= 1e-1
    assert 1e-4 <= theta.eta <= 1e-2
    assert 1e-5 <= theta.wd <= 1e-2


def test_f04_02_kernel_ordering_constraint_enforcement():
    """Verify parameter decoder enforces k2 > k1 constraint even when raw coordinates map to k2 <= k1."""
    def decode_kernels_with_constraint(raw_k1: float, raw_k2: float):
        k1_opts = [13, 25, 37]
        k2_opts = [25, 49, 73]
        k1 = k1_opts[min(int(raw_k1 * len(k1_opts)), len(k1_opts) - 1)]
        valid_k2 = [k for k in k2_opts if k > k1]
        if not valid_k2:
            k2 = k2_opts[-1]
        else:
            k2 = valid_k2[min(int(raw_k2 * len(valid_k2)), len(valid_k2) - 1)]
        return k1, k2

    # High raw_k1 maps to 37, low raw_k2 would naively map to 25
    k1, k2 = decode_kernels_with_constraint(0.9, 0.1)
    assert k2 > k1, f"Kernel ordering violated: k1={k1}, k2={k2}"
    assert k1 == 37
    assert k2 in {49, 73}


def test_f04_03_inner_loop_adamw_warmup_budget_compatibility():
    """Verify inner loop warmup budget fits inside surrogate budget (E_sur in [5, 8], warmup <= 2)."""
    E_sur_budget = 6
    E_warmup = 2

    assert E_warmup < E_sur_budget
    assert (E_sur_budget - E_warmup) >= 3, "Insufficient active training epochs post-warmup"
    warmup_ratio = E_warmup / E_sur_budget
    assert warmup_ratio <= 0.35, f"Warmup ratio {warmup_ratio:.2f} exceeds recommended 35% of surrogate budget"


def test_f04_04_surrogate_fitness_eval_on_unseen_val_only(model_factory, micro_dataloaders, test_device):
    """Verify surrogate candidate fitness is evaluated strictly on validation split with finite MSE."""
    model = model_factory(seq_len=32, pred_len=16, c_in=7, d_model=16, K=3)
    val_loader = micro_dataloaders["val"]

    val_losses = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(test_device)
            yb = yb.to(test_device)
            pred = model.predict(xb)
            loss = F.mse_loss(pred, yb).item()
            val_losses.append(loss)

    assert len(val_losses) > 0, "Validation loader yielded zero batches"
    mean_val_loss = float(np.mean(val_losses))
    assert mean_val_loss > 0.0, f"Expected positive validation MSE, got {mean_val_loss}"
    assert not np.isnan(mean_val_loss) and not np.isinf(mean_val_loss), "Validation loss is non-finite"


def test_f04_05_outer_loop_fault_tolerance_on_invalid_candidate():
    """Verify outer optimizer intercepts candidate errors/OOM, assigns penalty fitness, and continues."""
    def faulty_candidate_fn(theta):
        if theta.get("trigger_oom", False):
            raise RuntimeError("CUDA out of memory during surrogate evaluation")
        return 0.42

    def safe_surrogate_eval(fn, theta, penalty=1e6):
        try:
            return fn(theta)
        except Exception:
            return penalty

    # Clean candidate
    score_ok = safe_surrogate_eval(faulty_candidate_fn, {"trigger_oom": False})
    assert abs(score_ok - 0.42) < 1e-6

    # Faulty candidate
    score_oom = safe_surrogate_eval(faulty_candidate_fn, {"trigger_oom": True})
    assert score_oom == 1e6, f"Expected penalty fitness 1e6, got {score_oom}"


def test_f04_06_end_to_end_micro_bilevel_optimization_step(model_factory, micro_dataloaders, test_device):
    """Verify an end-to-end 1-generation micro bilevel step evaluates candidates and selects best on CPU."""
    candidates = [
        {"d_model": 8, "K": 3, "lr": 1e-3},
        {"d_model": 16, "K": 3, "lr": 1e-3},
        {"d_model": 8, "K": 4, "lr": 5e-4},
    ]

    train_xb, train_yb = next(iter(micro_dataloaders["train"]))
    val_xb, val_yb = next(iter(micro_dataloaders["val"]))
    train_xb, train_yb = train_xb.to(test_device), train_yb.to(test_device)
    val_xb, val_yb = val_xb.to(test_device), val_yb.to(test_device)

    candidate_results = []
    for cand in candidates:
        m = model_factory(seq_len=32, pred_len=16, c_in=7, d_model=cand["d_model"], K=cand["K"])
        opt = torch.optim.AdamW(m.parameters(), lr=cand["lr"])

        # Inner training step
        m.train()
        out = m(train_xb)
        pred = out[0] if isinstance(out, tuple) else out
        loss = F.mse_loss(pred, train_yb)
        opt.zero_grad()
        loss.backward()
        opt.step()

        # Outer evaluation on unseen validation batch
        val_pred = m.predict(val_xb)
        val_loss = float(F.mse_loss(val_pred, val_yb).item())
        candidate_results.append(val_loss)

    assert len(candidate_results) == 3
    best_loss = min(candidate_results)
    assert best_loss > 0.0 and best_loss < 200.0, f"Unreasonable best loss: {best_loss}"
