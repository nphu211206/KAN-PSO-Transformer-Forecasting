"""
Tree-Structured Parzen Estimator (TPE) Optimizer for Hyperparameter Optimization.
Supports native Optuna (TPESampler) when installed, and provides a fully self-contained,
zero-dependency FallbackTPEOptimizer with Parzen kernel density estimation and quantile
splitting matching Bergstra et al. (2011).

Operates on the bijective unit hypercube [0, 1]^7 and evaluates candidates in batches of
n_particles per generation to track swarm-compatible diversity S(t) and enforce strict
equal-compute budget parity.
"""

import math
import logging
from typing import Sequence, Optional, Callable, Dict, Any, Tuple, List, Union
import numpy as np
import pandas as pd

from optim.canonical_clpso import (
    BaseSwarmOptimizer,
    compute_population_diversity,
)
from optim.bilevel_optimizer import (
    BilevelSearchSpace,
    StructuralHyperparameters,
)

logger = logging.getLogger(__name__)

# Check for native Optuna availability
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    optuna = None  # type: ignore
    HAS_OPTUNA = False


# ==============================================================================
# 1. Fallback TPE Optimizer (Zero-Dependency Parzen Density Estimator)
# ==============================================================================

class FallbackTPEOptimizer(BaseSwarmOptimizer):
    """
    Genuine Tree-Structured Parzen Estimator (TPE) following Bergstra et al. (2011),
    implemented using pure NumPy / SciPy without external Optuna dependency.

    Models p(x | y) via two densities:
      l(x) = p(x | y < y*) using top gamma quantile (good configurations)
      g(x) = p(x | y >= y*) using remaining configurations (bad configurations)

    Candidates are drawn from l(x) and ranked by the acquisition ratio l(x) / g(x).
    Evaluated in generational batches of n_particles to track population diversity S(t).
    """

    def __init__(
        self,
        n_particles: int = 20,
        n_iterations: int = 10,
        lb: Optional[Sequence[float]] = None,
        ub: Optional[Sequence[float]] = None,
        seed: int = 42,
        gamma: float = 0.20,
        n_candidates: int = 24,
    ) -> None:
        if lb is None:
            lb = [0.0] * BilevelSearchSpace.DIM
        if ub is None:
            ub = [1.0] * BilevelSearchSpace.DIM

        super().__init__(n_particles, n_iterations, lb, ub, seed)
        self.gamma = float(gamma)
        self.n_candidates = int(n_candidates)

        # Observation memory: list of (position_1d, fitness_scalar)
        self.observations: List[Tuple[np.ndarray, float]] = []

    def init_swarm(self, fitness_fn: Optional[Callable[[np.ndarray], float]] = None) -> None:
        """Initializes generation 0 particles uniformly in [lb, ub] and evaluates them."""
        for d in range(self.dim):
            self.positions[:, d] = self.rng.uniform(self.lb[d], self.ub[d], size=self.n_particles)
            self.velocities[:, d] = 0.0

        self.pbest_positions = np.copy(self.positions)
        self.pbest_fitness = np.full(self.n_particles, fill_value=np.inf, dtype=np.float64)
        self.gbest_fitness = float("inf")
        self.history = []
        self.total_evaluations = 0
        self.observations = []

        if fitness_fn is not None:
            self._evaluate_initial_swarm(fitness_fn)

        self._initialized = True

    def _evaluate_initial_swarm(self, fitness_fn: Callable[[np.ndarray], float]) -> None:
        """Evaluates initial population to establish baseline pbest, gbest, and observations."""
        initial_fitnesses = []
        for i in range(self.n_particles):
            fit = float(fitness_fn(self.positions[i]))
            self.total_evaluations += 1
            initial_fitnesses.append(fit)
            self.pbest_fitness[i] = fit
            self.pbest_positions[i] = np.copy(self.positions[i])
            self.observations.append((np.copy(self.positions[i]), fit))

            if fit < self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_position = np.copy(self.positions[i])

        div = self.compute_diversity()
        self.history.append({
            "iteration": 0,
            "gbest_fitness": float(self.gbest_fitness),
            "gbest_position": self.gbest_position.copy().tolist(),
            "mean_fitness": float(np.mean(initial_fitnesses)),
            "min_fitness": float(np.min(initial_fitnesses)),
            "diversity": div,
            "evaluations": self.total_evaluations,
        })

    def _sample_candidate(self) -> np.ndarray:
        """
        Samples a single candidate coordinate vector x in [lb, ub] using Parzen estimator
        quantile ratio maximization.
        """
        n_obs = len(self.observations)
        if n_obs < max(self.n_particles, 4):
            # Startup phase: sample uniformly in search space
            cand = np.empty(self.dim, dtype=np.float64)
            for d in range(self.dim):
                cand[d] = self.rng.uniform(self.lb[d], self.ub[d])
            return cand

        # Extract past observations
        X = np.array([obs[0] for obs in self.observations], dtype=np.float64)
        Y = np.array([obs[1] for obs in self.observations], dtype=np.float64)

        # Sort by fitness ascending (minimization)
        order = np.argsort(Y)
        X_sorted = X[order]

        # Quantile split: top gamma are 'good' (l), rest are 'bad' (g)
        n_good = max(2, int(math.ceil(self.gamma * n_obs)))
        if n_good >= n_obs:
            n_good = max(1, n_obs - 1)

        X_good = X_sorted[:n_good]
        X_bad = X_sorted[n_good:]
        n_bad = len(X_bad)

        # Compute dimension-wise bandwidths using Silverman's rule of thumb
        h_good = np.empty(self.dim, dtype=np.float64)
        h_bad = np.empty(self.dim, dtype=np.float64)
        for d in range(self.dim):
            span = self.ub[d] - self.lb[d]
            std_g = float(np.std(X_good[:, d]))
            h_good[d] = max(std_g * (n_good ** (-0.2)), 0.05 * span) if std_g > 1e-6 else 0.10 * span

            std_b = float(np.std(X_bad[:, d])) if n_bad > 1 else span * 0.2
            h_bad[d] = max(std_b * (max(n_bad, 2) ** (-0.2)), 0.05 * span) if std_b > 1e-6 else 0.10 * span

        # Generate n_candidates points from l(x) and evaluate log acquisition ratio
        best_candidate: Optional[np.ndarray] = None
        best_ratio = -float("inf")

        for _ in range(self.n_candidates):
            # Sample candidate from mixture l(x)
            cand = np.empty(self.dim, dtype=np.float64)
            for d in range(self.dim):
                # Pick a random good point as Gaussian component center
                k = self.rng.randint(0, n_good)
                center = X_good[k, d]
                cand[d] = np.clip(self.rng.normal(center, h_good[d]), self.lb[d], self.ub[d])

            # Evaluate log l(cand) and log g(cand)
            log_l = 0.0
            log_g = 0.0
            eps = 1e-12

            for d in range(self.dim):
                # Density under good mixture
                diff_good = (cand[d] - X_good[:, d]) / h_good[d]
                dens_good = np.sum(np.exp(-0.5 * diff_good ** 2) / (math.sqrt(2.0 * math.pi) * h_good[d])) / n_good
                log_l += math.log(dens_good + eps)

                # Density under bad mixture
                diff_bad = (cand[d] - X_bad[:, d]) / h_bad[d]
                dens_bad = np.sum(np.exp(-0.5 * diff_bad ** 2) / (math.sqrt(2.0 * math.pi) * h_bad[d])) / n_bad
                log_g += math.log(dens_bad + eps)

            ratio = log_l - log_g
            if ratio > best_ratio or best_candidate is None:
                best_ratio = ratio
                best_candidate = cand

        assert best_candidate is not None
        return best_candidate

    def step(self, fitness_fn: Callable[[np.ndarray], float]) -> float:
        """
        Executes one generation of TPE search by generating and evaluating n_particles candidates.
        """
        if not self._initialized:
            self.init_swarm(fitness_fn)
        elif len(self.history) == 0:
            self._evaluate_initial_swarm(fitness_fn)

        current_fitnesses = []
        for i in range(self.n_particles):
            # Sample next candidate from Parzen estimator
            cand = self._sample_candidate()
            self.positions[i] = cand

            # Evaluate candidate
            fit = float(fitness_fn(cand))
            self.total_evaluations += 1
            current_fitnesses.append(fit)
            self.observations.append((np.copy(cand), fit))

            # Update personal and global bests
            if fit < self.pbest_fitness[i]:
                self.pbest_fitness[i] = fit
                self.pbest_positions[i] = np.copy(cand)

            if fit < self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_position = np.copy(cand)

        div = self.compute_diversity()
        self.history.append({
            "iteration": len(self.history),
            "gbest_fitness": float(self.gbest_fitness),
            "gbest_position": self.gbest_position.copy().tolist(),
            "mean_fitness": float(np.mean(current_fitnesses)),
            "min_fitness": float(np.min(current_fitnesses)),
            "diversity": div,
            "evaluations": self.total_evaluations,
        })

        return self.gbest_fitness

    def get_best_theta(self) -> StructuralHyperparameters:
        """Returns the decoded StructuralHyperparameters for the global best position."""
        return BilevelSearchSpace.decode(self.gbest_position)


# ==============================================================================
# 2. Native Optuna TPE Optimizer (with Automatic Fallback)
# ==============================================================================

class OptunaTPEOptimizer(BaseSwarmOptimizer):
    """
    Unified Tree-structured Parzen Estimator (TPE) Optimizer.
    Uses native optuna.samplers.TPESampler if Optuna is installed, or automatically
    delegates to FallbackTPEOptimizer if Optuna is absent.
    """

    def __init__(
        self,
        n_particles: int = 20,
        n_iterations: int = 10,
        lb: Optional[Sequence[float]] = None,
        ub: Optional[Sequence[float]] = None,
        seed: int = 42,
        gamma: float = 0.20,
        n_candidates: int = 24,
    ) -> None:
        if lb is None:
            lb = [0.0] * BilevelSearchSpace.DIM
        if ub is None:
            ub = [1.0] * BilevelSearchSpace.DIM

        super().__init__(n_particles, n_iterations, lb, ub, seed)
        self.gamma = float(gamma)
        self.n_candidates = int(n_candidates)

        if HAS_OPTUNA:
            self._use_native_optuna = True
            sampler = optuna.samplers.TPESampler(
                seed=seed,
                multivariate=True,
                n_startup_trials=n_particles,
                warn_independent_sampling=False,
            )
            self.study = optuna.create_study(direction="minimize", sampler=sampler)
        else:
            self._use_native_optuna = False
            logger.info("Optuna not installed. Using pure FallbackTPEOptimizer.")
            self._fallback = FallbackTPEOptimizer(
                n_particles=n_particles,
                n_iterations=n_iterations,
                lb=lb,
                ub=ub,
                seed=seed,
                gamma=gamma,
                n_candidates=n_candidates,
            )

    def init_swarm(self, fitness_fn: Optional[Callable[[np.ndarray], float]] = None) -> None:
        if not self._use_native_optuna:
            self._fallback.init_swarm(fitness_fn)
            self._sync_from_fallback()
            return

        self.history = []
        self.total_evaluations = 0
        self.pbest_fitness = np.full(self.n_particles, fill_value=np.inf, dtype=np.float64)
        self.gbest_fitness = float("inf")

        # Generate generation 0 trials via study.ask()
        trials = []
        for i in range(self.n_particles):
            trial = self.study.ask()
            trials.append(trial)
            pos = np.array([trial.suggest_float(f"x_{d}", self.lb[d], self.ub[d]) for d in range(self.dim)])
            self.positions[i] = pos
            self.velocities[i] = 0.0

        self.pbest_positions = np.copy(self.positions)

        if fitness_fn is not None:
            initial_fitnesses = []
            for i in range(self.n_particles):
                fit = float(fitness_fn(self.positions[i]))
                self.total_evaluations += 1
                initial_fitnesses.append(fit)
                self.study.tell(trials[i], fit)

                self.pbest_fitness[i] = fit
                self.pbest_positions[i] = np.copy(self.positions[i])
                if fit < self.gbest_fitness:
                    self.gbest_fitness = fit
                    self.gbest_position = np.copy(self.positions[i])

            div = self.compute_diversity()
            self.history.append({
                "iteration": 0,
                "gbest_fitness": float(self.gbest_fitness),
                "gbest_position": self.gbest_position.copy().tolist(),
                "mean_fitness": float(np.mean(initial_fitnesses)),
                "min_fitness": float(np.min(initial_fitnesses)),
                "diversity": div,
                "evaluations": self.total_evaluations,
            })

        self._initialized = True

    def _evaluate_initial_swarm(self, fitness_fn: Callable[[np.ndarray], float]) -> None:
        if not self._use_native_optuna:
            self._fallback._evaluate_initial_swarm(fitness_fn)
            self._sync_from_fallback()
            return

        initial_fitnesses = []
        for i in range(self.n_particles):
            fit = float(fitness_fn(self.positions[i]))
            self.total_evaluations += 1
            initial_fitnesses.append(fit)
            self.pbest_fitness[i] = fit
            self.pbest_positions[i] = np.copy(self.positions[i])
            if fit < self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_position = np.copy(self.positions[i])

        div = self.compute_diversity()
        self.history.append({
            "iteration": 0,
            "gbest_fitness": float(self.gbest_fitness),
            "gbest_position": self.gbest_position.copy().tolist(),
            "mean_fitness": float(np.mean(initial_fitnesses)),
            "min_fitness": float(np.min(initial_fitnesses)),
            "diversity": div,
            "evaluations": self.total_evaluations,
        })

    def step(self, fitness_fn: Callable[[np.ndarray], float]) -> float:
        if not self._use_native_optuna:
            val = self._fallback.step(fitness_fn)
            self._sync_from_fallback()
            return val

        if not self._initialized:
            self.init_swarm(fitness_fn)
        elif len(self.history) == 0:
            self._evaluate_initial_swarm(fitness_fn)

        current_fitnesses = []
        for i in range(self.n_particles):
            trial = self.study.ask()
            pos = np.array([trial.suggest_float(f"x_{d}", self.lb[d], self.ub[d]) for d in range(self.dim)])
            self.positions[i] = pos

            fit = float(fitness_fn(pos))
            self.total_evaluations += 1
            self.study.tell(trial, fit)
            current_fitnesses.append(fit)

            if fit < self.pbest_fitness[i]:
                self.pbest_fitness[i] = fit
                self.pbest_positions[i] = np.copy(pos)

            if fit < self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_position = np.copy(pos)

        div = self.compute_diversity()
        self.history.append({
            "iteration": len(self.history),
            "gbest_fitness": float(self.gbest_fitness),
            "gbest_position": self.gbest_position.copy().tolist(),
            "mean_fitness": float(np.mean(current_fitnesses)),
            "min_fitness": float(np.min(current_fitnesses)),
            "diversity": div,
            "evaluations": self.total_evaluations,
        })

        return self.gbest_fitness

    def _sync_from_fallback(self) -> None:
        """Syncs internal state from fallback optimizer."""
        self.positions = self._fallback.positions
        self.velocities = self._fallback.velocities
        self.pbest_positions = self._fallback.pbest_positions
        self.pbest_fitness = self._fallback.pbest_fitness
        self.gbest_position = self._fallback.gbest_position
        self.gbest_fitness = self._fallback.gbest_fitness
        self.total_evaluations = self._fallback.total_evaluations
        self.history = self._fallback.history
        self._initialized = self._fallback._initialized

    def get_best_theta(self) -> StructuralHyperparameters:
        """Returns the decoded StructuralHyperparameters for the global best position."""
        return BilevelSearchSpace.decode(self.gbest_position)


# Convenience alias matching dispatch / scope names
OptunaTPESolver = OptunaTPEOptimizer


# ==============================================================================
# 3. Helper Functions
# ==============================================================================

def decode_candidate(x: Union[Sequence[float], np.ndarray]) -> StructuralHyperparameters:
    """Decodes normalized coordinates x in [0, 1]^7 to StructuralHyperparameters."""
    return BilevelSearchSpace.decode(x)
