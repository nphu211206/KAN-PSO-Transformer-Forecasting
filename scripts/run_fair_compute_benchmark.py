#!/usr/bin/env python3
"""
Command-Line Interface Runner for Fair Compute Hyperparameter Optimization (HPO) Benchmark.
Compares Canonical CLPSO, Standard PSO, LDW-PSO, Uniform Random Search, and Optuna TPE
under strict evaluation budget parity B = N_p * (G_max + 1).

Usage Examples:
  # Fast smoke test (synthetic Rastrigin, 10 particles, 3 generations, ~1 second):
  python scripts/run_fair_compute_benchmark.py --smoke_test

  # Full synthetic benchmark (20 particles, 10 generations, 220 evals per optimizer):
  python scripts/run_fair_compute_benchmark.py --n_particles 20 --n_generations 10

  # Surrogate benchmark on ETTh1:
  python scripts/run_fair_compute_benchmark.py --mode surrogate --dataset ETTh1 --surrogate_epochs 3 --subsample_frac 0.20
"""

import os
import sys

# Ensure project root is in sys.path when running from scripts/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import logging
import pandas as pd

from optim.fair_compute_benchmark import FairComputeBenchmark

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_fair_compute_benchmark")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Fair Compute HPO Benchmark across swarm and Bayesian baselines."
    )

    # Core budget parameters
    parser.add_argument(
        "--n_particles",
        "--n-particles",
        type=int,
        default=20,
        help="Number of particles per generation (default: 20, smoke: 10).",
    )
    parser.add_argument(
        "--n_generations",
        "--n-generations",
        "--n_iterations",
        type=int,
        default=10,
        help="Number of generational iterations (default: 10, smoke: 3).",
    )
    parser.add_argument(
        "--smoke_test",
        "--smoke-test",
        "--fast_smoke",
        "--fast-smoke",
        action="store_true",
        help="Run fast smoke test with reduced budget (10 particles, 3 generations).",
    )

    # Benchmark mode
    parser.add_argument(
        "--mode",
        type=str,
        choices=["synthetic", "surrogate"],
        default="synthetic",
        help="Benchmark evaluation mode: 'synthetic' (default) or 'surrogate'.",
    )
    parser.add_argument(
        "--objective",
        type=str,
        choices=["rastrigin", "sphere"],
        default="rastrigin",
        help="Synthetic objective function (default: rastrigin).",
    )

    # Surrogate dataset parameters
    parser.add_argument(
        "--dataset",
        type=str,
        default="ETTh1",
        help="Surrogate dataset name (ETTh1, ETTm1, etc., default: ETTh1).",
    )
    parser.add_argument(
        "--surrogate_epochs",
        "--surrogate-epochs",
        type=int,
        default=5,
        help="Number of inner-loop training epochs per candidate (default: 5).",
    )
    parser.add_argument(
        "--subsample_frac",
        "--subsample-frac",
        type=float,
        default=0.25,
        help="Fraction of training samples for fast surrogate evaluation (default: 0.25).",
    )

    # Execution controls
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Execution device ('cpu' or 'cuda', default: cpu).",
    )

    # Output paths
    parser.add_argument(
        "--results_dir",
        "--results-dir",
        type=str,
        default="results",
        help="Directory to save output benchmark artifacts (default: results).",
    )
    parser.add_argument(
        "--output_csv",
        "--output-csv",
        type=str,
        default=None,
        help="Explicit output CSV path for master summary (optional).",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    n_particles = args.n_particles
    n_generations = args.n_generations
    benchmark_mode = args.mode
    surrogate_epochs = args.surrogate_epochs
    subsample_frac = args.subsample_frac

    if args.smoke_test:
        logger.info("Executing smoke test mode (10 particles, 3 generations, synthetic objective).")
        n_particles = 10
        n_generations = 3
        benchmark_mode = "synthetic"
        surrogate_epochs = 2
        subsample_frac = 0.10

    results_dir = args.results_dir
    if args.output_csv:
        results_dir = os.path.dirname(os.path.abspath(args.output_csv)) or "."

    benchmark = FairComputeBenchmark(
        n_particles=n_particles,
        n_generations=n_generations,
        benchmark_mode=benchmark_mode,
        synthetic_objective=args.objective,
        dataset_name=args.dataset,
        surrogate_epochs=surrogate_epochs,
        subsample_train_frac=subsample_frac,
        seed=args.seed,
        device=args.device,
        results_dir=results_dir,
        verbose=True,
    )

    results = benchmark.run()
    df_summary = results["summary"]

    if args.output_csv and os.path.abspath(args.output_csv) != os.path.abspath(
        os.path.join(results_dir, "HPO_FAIR_COMPUTE_BENCHMARK.csv")
    ):
        df_summary.to_csv(args.output_csv, index=False)
        logger.info(f"Custom master summary exported to: {args.output_csv}")

    logger.info("Fair Compute Benchmark run successfully completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
