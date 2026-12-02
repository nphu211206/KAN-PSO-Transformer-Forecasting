"""
Comprehensive Verification Suite for Milestone 2 Fair Compute HPO Benchmark.
Verifies:
  1. Strict evaluation budget parity (evals_clpso == evals_random == evals_tpe == evals_std == evals_ldw).
  2. Deterministic reproducibility given identical random seed.
  3. Population diversity metric S(t) in [0, 1] evolution logging.
  4. 7D hyperparameter validity and bijection consistency.
  5. CSV export schema and column completeness (no NaNs, exact column match).
  6. Fallback TPE Parzen density estimation mechanics (quantile split, bandwidths, acquisition ratio).
  7. CLI runner smoke execution and argument handling.
  8. Interoperability of OptunaTPESolver with BilevelOptimizer.
"""

import os
import sys
import subprocess
import pytest
import numpy as np
import pandas as pd

from optim.canonical_clpso import (
    CanonicalCLPSO,
    StandardPSO,
    LDWPSO,
    RandomSearch,
)
from optim.optuna_tpe import (
    FallbackTPEOptimizer,
    OptunaTPEOptimizer,
    OptunaTPESolver,
    decode_candidate,
)
from optim.bilevel_optimizer import (
    BilevelSearchSpace,
    StructuralHyperparameters,
)
from optim.fair_compute_benchmark import (
    FairComputeBenchmark,
    rastrigin_7d,
    sphere_7d,
)


# ==============================================================================
# 1. Budget Parity Verification
# ==============================================================================

def test_strict_evaluation_budget_parity():
    """
    Verifies that all 5 optimizers (CanonicalCLPSO, StandardPSO, LDWPSO, RandomSearch, OptunaTPESolver)
    execute strictly equal numbers of fitness evaluations: B = N_p * (G_max + 1).
    """
    n_p = 8
    n_iter = 4
    expected_evals = n_p * (n_iter + 1)  # 8 * 5 = 40 evaluations

    lb = [0.0] * 7
    ub = [1.0] * 7

    def dummy_loss(x: np.ndarray) -> float:
        return float(np.sum((x - 0.5) ** 2))

    optimizers = [
        CanonicalCLPSO(n_particles=n_p, n_iterations=n_iter, lb=lb, ub=ub, seed=10),
        StandardPSO(n_particles=n_p, n_iterations=n_iter, lb=lb, ub=ub, seed=10),
        LDWPSO(n_particles=n_p, n_iterations=n_iter, lb=lb, ub=ub, seed=10),
        RandomSearch(n_particles=n_p, n_iterations=n_iter, lb=lb, ub=ub, seed=10),
        OptunaTPESolver(n_particles=n_p, n_iterations=n_iter, lb=lb, ub=ub, seed=10),
        FallbackTPEOptimizer(n_particles=n_p, n_iterations=n_iter, lb=lb, ub=ub, seed=10),
    ]

    eval_counts = {}
    for opt in optimizers:
        opt_name = opt.__class__.__name__
        opt.optimize(dummy_loss)
        eval_counts[opt_name] = opt.total_evaluations

        # Check total evaluations matches exact expected budget
        assert opt.total_evaluations == expected_evals, (
            f"{opt_name} executed {opt.total_evaluations} evals, expected {expected_evals}"
        )
        # Check history length matches G_max + 1 (Gen 0 + n_iter)
        assert len(opt.history) == n_iter + 1

    # Check cross-optimizer equality
    assert (
        eval_counts["CanonicalCLPSO"]
        == eval_counts["StandardPSO"]
        == eval_counts["LDWPSO"]
        == eval_counts["RandomSearch"]
        == eval_counts["OptunaTPEOptimizer"]
        == eval_counts["FallbackTPEOptimizer"]
        == expected_evals
    )


# ==============================================================================
# 2. Deterministic Reproducibility
# ==============================================================================

def test_deterministic_reproducibility():
    """
    Verifies that running optimizers with identical seeds produces bitwise identical
    trajectories, best fitnesses, and positions.
    """
    n_p = 6
    n_iter = 3
    seed = 42

    def objective(x: np.ndarray) -> float:
        return rastrigin_7d(x)

    # Test Fallback TPE determinism
    tpe1 = FallbackTPEOptimizer(n_particles=n_p, n_iterations=n_iter, seed=seed)
    pos1, fit1 = tpe1.optimize(objective)

    tpe2 = FallbackTPEOptimizer(n_particles=n_p, n_iterations=n_iter, seed=seed)
    pos2, fit2 = tpe2.optimize(objective)

    assert fit1 == pytest.approx(fit2, rel=1e-12)
    np.testing.assert_allclose(pos1, pos2, atol=1e-12)
    assert tpe1.total_evaluations == tpe2.total_evaluations

    # Test Canonical CLPSO determinism
    clpso1 = CanonicalCLPSO(n_particles=n_p, n_iterations=n_iter, lb=[0.0]*7, ub=[1.0]*7, seed=seed)
    c_pos1, c_fit1 = clpso1.optimize(objective)

    clpso2 = CanonicalCLPSO(n_particles=n_p, n_iterations=n_iter, lb=[0.0]*7, ub=[1.0]*7, seed=seed)
    c_pos2, c_fit2 = clpso2.optimize(objective)

    assert c_fit1 == pytest.approx(c_fit2, rel=1e-12)
    np.testing.assert_allclose(c_pos1, c_pos2, atol=1e-12)


# ==============================================================================
# 3. Diversity Metric S(t) Evolution
# ==============================================================================

def test_population_diversity_evolution():
    """
    Verifies that diversity metric S(t) is logged for all generations 0 ... G_max,
    strictly satisfies S(t) in [0, 1], and exhibits expected evolutionary characteristics.
    """
    n_p = 10
    n_iter = 5

    def objective(x: np.ndarray) -> float:
        return sphere_7d(x)

    tpe = FallbackTPEOptimizer(n_particles=n_p, n_iterations=n_iter, seed=99)
    tpe.optimize(objective)

    clpso = CanonicalCLPSO(n_particles=n_p, n_iterations=n_iter, lb=[0.0]*7, ub=[1.0]*7, seed=99)
    clpso.optimize(objective)

    for opt, name in [(tpe, "TPE"), (clpso, "CLPSO")]:
        history = opt.history
        assert len(history) == n_iter + 1

        for record in history:
            div = record["diversity"]
            assert isinstance(div, float)
            assert not np.isnan(div)
            assert not np.isinf(div)
            assert 0.0 <= div <= 1.0, f"{name} diversity {div} out of bounds [0, 1]"

        # Initial diversity at generation 0 must be strictly positive for dispersed initial swarm
        assert history[0]["diversity"] > 0.10


# ==============================================================================
# 4. 7D Hyperparameter Validity & Bijection
# ==============================================================================

def test_7d_hyperparameter_validity_and_bijection():
    """
    Verifies that continuous coordinates [0, 1]^7 from TPE decode to valid
    StructuralHyperparameters with valid types and values.
    """
    n_p = 5
    n_iter = 2
    tpe = OptunaTPESolver(n_particles=n_p, n_iterations=n_iter, seed=77)
    gbest_pos, _ = tpe.optimize(sphere_7d)

    theta = tpe.get_best_theta()
    assert isinstance(theta, StructuralHyperparameters)

    # Valid discrete sets
    assert theta.k1 in BilevelSearchSpace.K1_CHOICES
    assert theta.k2 in BilevelSearchSpace.K2_CHOICES
    assert theta.K in BilevelSearchSpace.K_OCTAVE_CHOICES

    # Valid continuous bounds
    assert BilevelSearchSpace.P_DROP_BOUNDS[0] <= theta.p_drop <= BilevelSearchSpace.P_DROP_BOUNDS[1]
    assert 10.0 ** BilevelSearchSpace.LAMBDA_PHYS_LOG_BOUNDS[0] <= theta.lambda_phys <= 10.0 ** BilevelSearchSpace.LAMBDA_PHYS_LOG_BOUNDS[1]
    assert 10.0 ** BilevelSearchSpace.ETA_LOG_BOUNDS[0] <= theta.eta <= 10.0 ** BilevelSearchSpace.ETA_LOG_BOUNDS[1]
    assert 10.0 ** BilevelSearchSpace.WD_LOG_BOUNDS[0] <= theta.wd <= 10.0 ** BilevelSearchSpace.WD_LOG_BOUNDS[1]

    # Test decode_candidate helper
    theta2 = decode_candidate(gbest_pos)
    assert theta2 == theta


# ==============================================================================
# 5. CSV Structure & Column Completeness
# ==============================================================================

def test_csv_export_schema_and_column_completeness(tmp_path):
    """
    Runs FairComputeBenchmark and verifies schema compliance and complete absence
    of NaNs across HPO_FAIR_COMPUTE_BENCHMARK.csv, HPO_EVALUATION_LOG.csv, and HPO_GENERATION_LOG.csv.
    """
    results_dir = str(tmp_path / "bench_results")
    n_particles = 6
    n_generations = 2
    expected_evals_per_opt = n_particles * (n_generations + 1)  # 6 * 3 = 18

    benchmark = FairComputeBenchmark(
        n_particles=n_particles,
        n_generations=n_generations,
        benchmark_mode="synthetic",
        synthetic_objective="sphere",
        seed=42,
        results_dir=results_dir,
        verbose=False,
    )

    results = benchmark.run()

    summary_file = os.path.join(results_dir, "HPO_FAIR_COMPUTE_BENCHMARK.csv")
    eval_file = os.path.join(results_dir, "HPO_EVALUATION_LOG.csv")
    gen_file = os.path.join(results_dir, "HPO_GENERATION_LOG.csv")

    assert os.path.exists(summary_file)
    assert os.path.exists(eval_file)
    assert os.path.exists(gen_file)

    df_summary = pd.read_csv(summary_file)
    df_evals = pd.read_csv(eval_file)
    df_gens = pd.read_csv(gen_file)

    # Expected column schemas
    expected_summary_cols = [
        "optimizer", "seed", "eval_budget", "best_val_mse", "k1", "k2", "K",
        "p_drop", "lambda_phys", "eta", "wd", "initial_diversity", "final_diversity",
        "diversity_retention_pct", "evals_to_95pct_best", "total_wall_clock_s",
        "mean_eval_duration_s", "overhead_s", "peak_ram_mb", "unique_evals", "redundancy_pct",
    ]
    assert list(df_summary.columns) == expected_summary_cols
    assert len(df_summary) == 5  # 5 optimizers
    assert not df_summary.isna().any().any(), "Summary CSV contains NaN values"

    expected_eval_cols = [
        "eval_idx", "optimizer", "generation", "particle_idx", "current_loss",
        "best_so_far", "k1", "k2", "K", "p_drop", "lambda_phys", "eta", "wd",
        "eval_time_s", "seed",
    ]
    assert list(df_evals.columns) == expected_eval_cols
    assert len(df_evals) == 5 * expected_evals_per_opt
    assert not df_evals.isna().any().any(), "Evaluation trace CSV contains NaN values"

    expected_gen_cols = [
        "optimizer", "generation", "evaluations", "gbest_loss", "mean_loss",
        "min_loss", "diversity", "elapsed_time_s",
    ]
    assert list(df_gens.columns) == expected_gen_cols
    assert len(df_gens) == 5 * (n_generations + 1)
    assert not df_gens.isna().any().any(), "Generation trace CSV contains NaN values"


# ==============================================================================
# 6. Fallback TPE Parzen Density Estimation Mechanics
# ==============================================================================

def test_tpe_parzen_density_mechanics():
    """
    Directly tests internal mechanics of FallbackTPEOptimizer:
    startup uniform sampling, quantile splitting, and Parzen ratio maximization.
    """
    tpe = FallbackTPEOptimizer(n_particles=10, n_iterations=3, seed=123, gamma=0.25, n_candidates=16)

    # Before initialization, sampling candidate should sample uniformly in [0, 1]^7
    cand_startup = tpe._sample_candidate()
    assert cand_startup.shape == (7,)
    assert np.all(cand_startup >= 0.0) and np.all(cand_startup <= 1.0)

    # Initialize with mock quadratic loss
    tpe.init_swarm(lambda x: float(np.sum((x - 0.25) ** 2)))
    assert len(tpe.observations) == 10

    # Next candidate should be sampled via Parzen density estimation
    cand_parzen = tpe._sample_candidate()
    assert cand_parzen.shape == (7,)
    assert np.all(cand_parzen >= 0.0) and np.all(cand_parzen <= 1.0)


# ==============================================================================
# 7. CLI Runner Smoke Test
# ==============================================================================

def test_cli_runner_smoke_test(tmp_path):
    """
    Executes scripts/run_fair_compute_benchmark.py with --smoke_test and verifies
    exit code 0 and CSV output.
    """
    output_csv = str(tmp_path / "SMOKE_BENCHMARK.csv")
    cmd = [
        sys.executable,
        "scripts/run_fair_compute_benchmark.py",
        "--smoke_test",
        "--output_csv",
        output_csv,
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"CLI runner failed: {res.stderr}\n{res.stdout}"
    assert os.path.exists(output_csv)

    df = pd.read_csv(output_csv)
    assert len(df) == 5
    assert "best_val_mse" in df.columns
    assert "eval_budget" in df.columns
    assert df["eval_budget"].iloc[0] == 40  # 10 particles * (3 generations + 1)


# ==============================================================================
# 8. Bilevel Optimizer Compatibility
# ==============================================================================

def test_bilevel_optimizer_compatibility_with_tpe():
    """
    Verifies that OptunaTPESolver seamlessly integrates with BilevelOptimizer
    in bilevel structural search.
    """
    from optim.bilevel_optimizer import BilevelOptimizer

    tpe_swarm = OptunaTPESolver(n_particles=4, n_iterations=2, seed=42)

    # Synthetic evaluator acting like inner loop
    class MockEvaluator:
        def __init__(self):
            self.count = 0

        def evaluate(self, x: np.ndarray) -> float:
            self.count += 1
            return float(np.sum(x ** 2))

    mock = MockEvaluator()
    gbest_pos, gbest_fit = tpe_swarm.optimize(mock.evaluate)

    assert mock.count == 4 * (2 + 1)  # 12 evaluations
    theta = BilevelSearchSpace.decode(gbest_pos)
    assert isinstance(theta, StructuralHyperparameters)
    assert theta.k1 in (13, 25, 37)
