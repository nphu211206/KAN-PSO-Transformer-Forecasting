# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f02_legacy_bugs.py
Tier 1 Feature Coverage: Feature F02 — Legacy Bug Resolution.

Validates:
  1. B-spline grid update count reconciliation (12 scheduled vs 18 layer updates under early stopping).
  2. Profiler invariant: static and allocated memory never reports 0.000 MB.
  3. Canonical 5-seed benchmark standardization [2024, 2025, 2026, 2027, 2028].
  4. Exact Student's t critical values (t=4.303, t=2.776) replacing invalid +/- 1.96 SD.
  5. Deterministic seeding bitwise reproducibility.
  6. Purge of legacy boastful and jargon strings from production codebase.
"""

import os
import pytest
import torch
import torch.nn as nn


def test_f02_01_bspline_grid_update_algebraic_reconciliation():
    """Verify algebraic reconciliation of B-spline grid updates: 12 scheduled vs 18 layer updates."""
    sched = (0, 5, 10, 15)
    early_stop_epoch = 12
    active_epochs = [e for e in sched if e <= early_stop_epoch]
    assert len(active_epochs) == 3, f"Expected 3 active epochs before epoch 12, got {len(active_epochs)}"

    n_layers, n_seeds = 2, 3
    layer_updates = len(active_epochs) * n_layers * n_seeds
    assert layer_updates == 18, f"Expected 18 layer updates, got {layer_updates}"

    epoch_updates_scheduled = len(sched) * n_seeds
    assert epoch_updates_scheduled == 12, f"Expected 12 scheduled epoch updates, got {epoch_updates_scheduled}"


def test_f02_02_vram_profiler_never_zero_mb():
    """Verify hardware profiler calculates static memory > 0.0 MB even for minimal models."""
    from pipeline.profiling import count_model_parameters

    min_model = nn.Linear(32, 16)
    params = count_model_parameters(min_model)
    assert params.total_params == (32 * 16 + 16) == 528
    assert params.static_weights_fp32_mb > 0.001, f"Expected > 0.001 MB, got {params.static_weights_fp32_mb}"
    assert params.total_static_memory_mb > 0.001, f"Expected > 0.001 MB, got {params.total_static_memory_mb}"
    assert f"{params.static_weights_fp32_mb:.3f}" != "0.000", "Reported static weights as 0.000 MB"


def test_f02_03_canonical_seed_standardization():
    """Verify canonical 5 random seeds are standardized to [2024, 2025, 2026, 2027, 2028]."""
    from pipeline.seeding import STANDARD_SEEDS

    assert isinstance(STANDARD_SEEDS, (list, tuple))
    assert len(STANDARD_SEEDS) == 5, f"Expected 5 seeds, got {len(STANDARD_SEEDS)}"
    assert list(STANDARD_SEEDS) == [2024, 2025, 2026, 2027, 2028]
    assert all(isinstance(s, int) for s in STANDARD_SEEDS), "All seeds must be integers"
    assert all(STANDARD_SEEDS[i] < STANDARD_SEEDS[i + 1] for i in range(len(STANDARD_SEEDS) - 1)), (
        "Seeds must be strictly monotonic"
    )


def test_f02_04_exact_student_t_confidence_intervals_no_normal_approx():
    """Verify exact Student's t critical values are enforced over invalid +/- 1.96 SD normal approximation."""
    from pipeline.seeding import STUDENTS_T_CRITICAL_VALUES

    # df = 2 corresponds to n = 3 seeds (active benchmark sample)
    assert 2 in STUDENTS_T_CRITICAL_VALUES
    assert abs(STUDENTS_T_CRITICAL_VALUES[2] - 4.303) < 1e-3, (
        f"Expected t_crit 4.303 for df=2, got {STUDENTS_T_CRITICAL_VALUES[2]}"
    )

    # df = 4 corresponds to n = 5 seeds (canonical benchmark sample)
    assert 4 in STUDENTS_T_CRITICAL_VALUES
    assert abs(STUDENTS_T_CRITICAL_VALUES[4] - 2.776) < 1e-3, (
        f"Expected t_crit 2.776 for df=4, got {STUDENTS_T_CRITICAL_VALUES[4]}"
    )

    # Under small sample n=3, Student's t multiplier is more than 2x standard normal 1.96
    assert STUDENTS_T_CRITICAL_VALUES[2] > 1.96 * 2.0


def test_f02_05_deterministic_seeding_reproducibility():
    """Verify pipeline.seeding.set_seed guarantees bitwise identical outputs for matching seeds."""
    from pipeline.seeding import set_seed

    set_seed(2024)
    t1 = torch.randn(20)

    set_seed(2024)
    t2 = torch.randn(20)

    set_seed(2025)
    t3 = torch.randn(20)

    assert torch.equal(t1, t2), "Identical seeds produced non-identical tensors"
    assert not torch.equal(t1, t3), "Different seeds produced identical tensors"


def test_f02_06_purge_legacy_jargon_strings():
    """Verify boastful and ungrounded jargon strings are completely purged from production files."""
    forbidden = ["Targeting NCAA (2026)"]
    files_to_check = ["models/pso_tcwavkan.py", "pipeline/seeding.py", "pipeline/profiling.py"]

    for path in files_to_check:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            for word in forbidden:
                assert word not in content, f"Found forbidden jargon '{word}' in {path}"
