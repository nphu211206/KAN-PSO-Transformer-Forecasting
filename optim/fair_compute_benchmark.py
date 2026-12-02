"""
Fair Compute Hyperparameter Optimization (HPO) Benchmark Framework.
Enforces strict evaluation budget parity across metaheuristic and Bayesian optimizers:
  1. Canonical CLPSO (Maurice Clerc constriction, single-exemplar velocity, tournament selection, self-learning guard E09, stagnation refresh m=3)
  2. Standard PSO (Clerc constriction with dual cognitive and social attractors)
  3. LDW-PSO (Linearly Decreasing Inertia Weight decay w(t) in [0.90 -> 0.40])
  4. Random Search (Uniform hypercube sampling baseline)
  5. Optuna TPE / Fallback TPE (Tree-structured Parzen Estimator baseline)

Strict Budget Condition:
  Every optimizer is allocated strictly B = N_p * (G_max + 1) function evaluations.
Tracks real-time telemetry:
  - Best-so-far validation MSE curves
  - Population diversity S(t) in [0, 1] across generational intervals
  - Wall-clock runtime and memory profiling
  - Exports cleanly to results/HPO_FAIR_COMPUTE_BENCHMARK.csv, HPO_EVALUATION_LOG.csv, HPO_GENERATION_LOG.csv
"""

import os
import gc
import time
import math
import logging
import tracemalloc
from typing import Sequence, Optional, Callable, Dict, Any, Tuple, List, Union
import numpy as np
import pandas as pd
import torch

from optim.canonical_clpso import (
    BaseSwarmOptimizer,
    CanonicalCLPSO,
    StandardPSO,
    LDWPSO,
    RandomSearch,
    compute_population_diversity,
)
from optim.optuna_tpe import (
    OptunaTPEOptimizer,
    FallbackTPEOptimizer,
    OptunaTPESolver,
)
from optim.bilevel_optimizer import (
    BilevelSearchSpace,
    StructuralHyperparameters,
    eval_surrogate_fitness,
    build_tcwavkan_from_theta,
)

logger = logging.getLogger(__name__)


# ==============================================================================
# Synthetic Objective Functions for Accelerated Parity Verification
# ==============================================================================

def rastrigin_7d(x: np.ndarray) -> float:
    """
    Standard Rastrigin multimodal function mapped from unit hypercube [0, 1]^7
    to [-5.12, 5.12]^7. Global minimum is 0.0 at x = [0.5]^7.
    """
    z = (np.asarray(x, dtype=np.float64) - 0.5) * 10.24
    d = len(z)
    return float(10.0 * d + np.sum(z ** 2 - 10.0 * np.cos(2.0 * math.pi * z)))


def sphere_7d(x: np.ndarray) -> float:
    """
    Continuous Sphere function mapped from unit hypercube [0, 1]^7
    to [-2.0, 2.0]^7. Global minimum is 0.0 at x = [0.5]^7.
    """
    z = (np.asarray(x, dtype=np.float64) - 0.5) * 4.0
    return float(np.sum(z ** 2))


# ==============================================================================
# Fair Compute Benchmark Coordinator
# ==============================================================================

class FairComputeBenchmark:
    """
    Fair Compute Benchmark Orchestrator comparing 5 metaheuristic and Bayesian optimizers
    under identical evaluation budgets B = N_p * (G_max + 1).
    """

    AVAILABLE_OPTIMIZERS = [
        "CanonicalCLPSO",
        "StandardPSO",
        "LDWPSO",
        "RandomSearch",
        "OptunaTPE",
    ]

    def __init__(
        self,
        n_particles: int = 20,
        n_generations: int = 10,
        benchmark_mode: str = "synthetic",  # "synthetic" or "surrogate"
        synthetic_objective: str = "rastrigin",  # "rastrigin" or "sphere"
        dataset_name: str = "ETTh1",
        surrogate_epochs: int = 5,
        subsample_train_frac: float = 0.25,
        seq_len: int = 96,
        pred_len: int = 96,
        seed: int = 42,
        eval_seed: int = 42,
        device: str = "cpu",
        results_dir: str = "results",
        optimizers: Optional[List[str]] = None,
        verbose: bool = True,
    ) -> None:
        self.n_particles = int(n_particles)
        self.n_generations = int(n_generations)
        self.benchmark_mode = benchmark_mode.lower()
        self.synthetic_objective = synthetic_objective.lower()
        self.dataset_name = dataset_name
        self.surrogate_epochs = int(surrogate_epochs)
        self.subsample_train_frac = float(subsample_train_frac)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.seed = int(seed)
        self.eval_seed = int(eval_seed)
        self.device = device
        self.results_dir = results_dir
        self.verbose = bool(verbose)

        # Expected evaluation budget: Gen 0 (N_p) + G_max * N_p = N_p * (G_max + 1)
        self.expected_budget = self.n_particles * (self.n_generations + 1)

        # Select optimizers
        if optimizers is None:
            self.optimizers = list(self.AVAILABLE_OPTIMIZERS)
        else:
            self.optimizers = [opt for opt in optimizers if opt in self.AVAILABLE_OPTIMIZERS]
            if not self.optimizers:
                raise ValueError(f"No valid optimizers selected from {self.AVAILABLE_OPTIMIZERS}")

        # DataLoaders for surrogate mode (initialized lazily)
        self._sur_train_loader = None
        self._sur_val_loader = None

        # Data collection buffers
        self.summary_records: List[Dict[str, Any]] = []
        self.evaluation_records: List[Dict[str, Any]] = []
        self.generation_records: List[Dict[str, Any]] = []

    def _init_surrogate_data(self) -> None:
        """Initializes surrogate DataLoaders if in surrogate mode."""
        if self.benchmark_mode == "surrogate" and self._sur_train_loader is None:
            from optim.surrogate_split import make_surrogate_dataloaders
            if self.verbose:
                print(f"[Benchmark] Initializing leak-free surrogate split for {self.dataset_name}...")
            train_loader, val_loader, _, _ = make_surrogate_dataloaders(
                dataset_name=self.dataset_name,
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                subsample_train_frac=self.subsample_train_frac,
            )
            self._sur_train_loader = train_loader
            self._sur_val_loader = val_loader

    def _create_optimizer_instance(self, opt_name: str) -> BaseSwarmOptimizer:
        """Instantiates the specified optimizer with strict parameter parity."""
        lb = [0.0] * BilevelSearchSpace.DIM
        ub = [1.0] * BilevelSearchSpace.DIM

        if opt_name == "CanonicalCLPSO":
            return CanonicalCLPSO(
                n_particles=self.n_particles,
                n_iterations=self.n_generations,
                lb=lb,
                ub=ub,
                seed=self.seed,
                refresh_gap=3,
            )
        elif opt_name == "StandardPSO":
            return StandardPSO(
                n_particles=self.n_particles,
                n_iterations=self.n_generations,
                lb=lb,
                ub=ub,
                seed=self.seed,
            )
        elif opt_name == "LDWPSO":
            return LDWPSO(
                n_particles=self.n_particles,
                n_iterations=self.n_generations,
                lb=lb,
                ub=ub,
                seed=self.seed,
            )
        elif opt_name == "RandomSearch":
            return RandomSearch(
                n_particles=self.n_particles,
                n_iterations=self.n_generations,
                lb=lb,
                ub=ub,
                seed=self.seed,
            )
        elif opt_name in ("OptunaTPE", "OptunaTPESolver"):
            return OptunaTPESolver(
                n_particles=self.n_particles,
                n_iterations=self.n_generations,
                lb=lb,
                ub=ub,
                seed=self.seed,
            )
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")

    def run(self) -> Dict[str, pd.DataFrame]:
        """
        Executes the fair compute benchmark across all configured optimizers.
        Returns dictionary of DataFrames: {'summary', 'evaluations', 'generations'}.
        """
        self.summary_records = []
        self.evaluation_records = []
        self.generation_records = []

        if self.benchmark_mode == "surrogate":
            self._init_surrogate_data()

        if self.verbose:
            print("=" * 82)
            print("Starting Fair Compute HPO Benchmark Suite")
            print(f"Mode: {self.benchmark_mode} | Budget per Optimizer: {self.expected_budget} evaluations")
            print(f"Population N_p: {self.n_particles} | Generations: {self.n_generations} | Seed: {self.seed}")
            print(f"Comparing Optimizers: {self.optimizers}")
            print("=" * 82)

        for opt_name in self.optimizers:
            self._run_single_optimizer(opt_name)

        # Assemble DataFrames
        df_summary = pd.DataFrame(self.summary_records)
        df_evals = pd.DataFrame(self.evaluation_records)
        df_gens = pd.DataFrame(self.generation_records)

        # Auto-export results
        self.export_results(df_summary, df_evals, df_gens)

        if self.verbose:
            print("=" * 82)
            print("Fair Compute Benchmark Complete! Summary:")
            print(df_summary[["optimizer", "best_val_mse", "final_diversity", "total_wall_clock_s", "eval_budget"]].to_string())
            print("=" * 82)

        return {
            "summary": df_summary,
            "evaluations": df_evals,
            "generations": df_gens,
        }

    def _run_single_optimizer(self, opt_name: str) -> None:
        """Executes benchmark run for one optimizer, tracking memory, runtime, and diversity."""
        if self.verbose:
            print(f"\n--- Running Benchmark: {opt_name} (Budget: {self.expected_budget} evals) ---")

        opt = self._create_optimizer_instance(opt_name)

        eval_counter = 0
        eval_durations: List[float] = []
        running_best_loss = float("inf")
        loss_history: List[float] = []
        visited_positions: List[Tuple[float, ...]] = []

        # Build raw objective function
        if self.benchmark_mode == "surrogate":
            num_features = 1
            if self._sur_train_loader is not None:
                sample_x, _ = next(iter(self._sur_train_loader))
                num_features = sample_x.shape[-1]

            def raw_objective(pos: np.ndarray) -> float:
                theta = BilevelSearchSpace.decode(pos)
                loss = eval_surrogate_fitness(
                    model_fn=lambda kw: build_tcwavkan_from_theta(
                        theta=theta,
                        sl=self.seq_len,
                        pl=self.pred_len,
                        d_model=32,
                        num_features=num_features,
                    ),
                    theta=theta,
                    sur_train_loader=self._sur_train_loader,
                    sur_val_loader=self._sur_val_loader,
                    epochs=self.surrogate_epochs,
                    device=self.device,
                    seed=self.eval_seed,
                )
                return float(loss)
        else:
            if self.synthetic_objective == "sphere":
                raw_objective = sphere_7d
            else:
                raw_objective = rastrigin_7d

        # Instrument objective function to log per-evaluation granular trace
        def instrumented_objective(pos: np.ndarray) -> float:
            nonlocal eval_counter, running_best_loss
            eval_counter += 1
            t_eval_start = time.perf_counter()

            loss = raw_objective(pos)
            t_eval_end = time.perf_counter()
            duration = t_eval_end - t_eval_start
            eval_durations.append(duration)

            if loss < running_best_loss:
                running_best_loss = loss
            loss_history.append(loss)
            visited_positions.append(tuple(np.round(pos, 6).tolist()))

            # Decode theta for record
            theta = BilevelSearchSpace.decode(pos)
            curr_gen = eval_counter // self.n_particles
            part_idx = eval_counter % self.n_particles

            self.evaluation_records.append({
                "eval_idx": eval_counter,
                "optimizer": opt_name,
                "generation": curr_gen,
                "particle_idx": part_idx,
                "current_loss": float(loss),
                "best_so_far": float(running_best_loss),
                "k1": int(theta.k1),
                "k2": int(theta.k2),
                "K": int(theta.K),
                "p_drop": float(theta.p_drop),
                "lambda_phys": float(theta.lambda_phys),
                "eta": float(theta.eta),
                "wd": float(theta.wd),
                "eval_time_s": float(duration),
                "seed": self.seed,
            })

            return loss

        # Run with memory tracing and wall-clock timing
        tracemalloc.start()
        t_start = time.perf_counter()

        gbest_pos, gbest_fit = opt.optimize(instrumented_objective, verbose=False)

        t_end = time.perf_counter()
        current_ram, peak_ram = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        total_wall_clock = t_end - t_start
        peak_ram_mb = peak_ram / (1024.0 * 1024.0)

        # STRICT BUDGET PARITY ASSERTION
        if opt.total_evaluations != self.expected_budget:
            raise AssertionError(
                f"Budget parity violation in {opt_name}: "
                f"expected {self.expected_budget} evaluations, got {opt.total_evaluations}"
            )

        # Log per-generation trace
        for entry in opt.history:
            self.generation_records.append({
                "optimizer": opt_name,
                "generation": entry["iteration"],
                "evaluations": entry["evaluations"],
                "gbest_loss": float(entry["gbest_fitness"]),
                "mean_loss": float(entry["mean_fitness"]),
                "min_loss": float(entry["min_fitness"]),
                "diversity": float(entry["diversity"]),
                "elapsed_time_s": float(total_wall_clock * (entry["evaluations"] / self.expected_budget)),
            })

        # Calculate summary metrics
        init_diversity = float(opt.history[0]["diversity"])
        final_diversity = float(opt.history[-1]["diversity"])
        div_retention = (final_diversity / init_diversity * 100.0) if init_diversity > 1e-12 else 0.0

        # Evals to 95% best
        initial_loss = loss_history[0] if loss_history else gbest_fit
        threshold_95 = initial_loss - 0.95 * (initial_loss - gbest_fit)
        evals_95 = self.expected_budget
        for idx, loss_val in enumerate(loss_history, 1):
            if loss_val <= threshold_95:
                evals_95 = idx
                break

        # Redundancy metric
        unique_positions = len(set(visited_positions))
        redundancy_pct = (1.0 - unique_positions / self.expected_budget) * 100.0

        mean_eval_dur = float(np.mean(eval_durations)) if eval_durations else 0.0
        sum_eval_dur = float(np.sum(eval_durations)) if eval_durations else 0.0
        overhead_s = max(0.0, total_wall_clock - sum_eval_dur)

        best_theta = BilevelSearchSpace.decode(gbest_pos)

        summary_row = {
            "optimizer": opt_name,
            "seed": self.seed,
            "eval_budget": self.expected_budget,
            "best_val_mse": float(gbest_fit),
            "k1": int(best_theta.k1),
            "k2": int(best_theta.k2),
            "K": int(best_theta.K),
            "p_drop": float(best_theta.p_drop),
            "lambda_phys": float(best_theta.lambda_phys),
            "eta": float(best_theta.eta),
            "wd": float(best_theta.wd),
            "initial_diversity": init_diversity,
            "final_diversity": final_diversity,
            "diversity_retention_pct": float(div_retention),
            "evals_to_95pct_best": int(evals_95),
            "total_wall_clock_s": float(total_wall_clock),
            "mean_eval_duration_s": float(mean_eval_dur),
            "overhead_s": float(overhead_s),
            "peak_ram_mb": float(peak_ram_mb),
            "unique_evals": int(unique_positions),
            "redundancy_pct": float(redundancy_pct),
        }
        self.summary_records.append(summary_row)

        if self.verbose:
            print(
                f"[{opt_name}] Best Loss: {gbest_fit:.6f} | "
                f"Div: {init_diversity:.4f} -> {final_diversity:.4f} ({div_retention:.1f}% retained) | "
                f"Time: {total_wall_clock:.2f}s | RAM: {peak_ram_mb:.1f}MB"
            )

        # Force garbage collection
        gc.collect()

    def export_results(
        self,
        df_summary: pd.DataFrame,
        df_evals: pd.DataFrame,
        df_gens: pd.DataFrame,
    ) -> None:
        """Exports benchmark metrics and traces to CSV files in results_dir."""
        os.makedirs(self.results_dir, exist_ok=True)

        summary_path = os.path.join(self.results_dir, "HPO_FAIR_COMPUTE_BENCHMARK.csv")
        eval_path = os.path.join(self.results_dir, "HPO_EVALUATION_LOG.csv")
        gen_path = os.path.join(self.results_dir, "HPO_GENERATION_LOG.csv")

        df_summary.to_csv(summary_path, index=False)
        df_evals.to_csv(eval_path, index=False)
        df_gens.to_csv(gen_path, index=False)

        if self.verbose:
            print(f"[Benchmark] Saved master summary: {summary_path}")
            print(f"[Benchmark] Saved evaluation trace: {eval_path}")
            print(f"[Benchmark] Saved generation trace: {gen_path}")
