# -*- coding: utf-8 -*-
"""
==============================================================================
optim/canonical_clpso.py — Canonical CLPSO & Fair Parity Swarm Baselines
==============================================================================
Milestone M2: Bilevel Swarm Optimization & Metaheuristic Scientists
Target Publication: Neural Computing and Applications (Springer Nature NCAA, Q1)

Theoretical Foundations:
  1. Canonical CLPSO:
     - Liang, Qin, Suganthan, & Baskar (2006). "Comprehensive learning particle
       swarm optimizer for global optimization of multimodal functions."
       IEEE Transactions on Evolutionary Computation, 10(3), 281-295.
  2. Clerc Constriction Factor:
     - Clerc & Kennedy (2002). "The particle swarm - explosion, stability, and
       convergence in a multidimensional complex space."
       IEEE Transactions on Evolutionary Computation, 6(1), 58-73.
  3. LDW-PSO:
     - Shi & Eberhart (1998). "A modified particle swarm optimizer."
       IEEE World Congress on Computational Intelligence.
  4. Swarm Population Diversity Metric S(t):
     - Normalized Euclidean dispersion across hyper-diagonal |L|.

Features:
  - Exact single-exemplar velocity equation (no dual cognitive pull).
  - Pure tournament exemplar selection (no gbest contamination).
  - Stagnation counter stag_i with configurable refresh gap m in {2, 3}.
  - Proper generation-0 fitness initialization (no inf <= inf defect).
  - Velocity clamping v_max = 0.20 * (ub - lb).
  - Population diversity S(t) logging across all baselines.
  - Evaluation budget parity (Np * G_max) for CLPSO, Standard PSO, LDW-PSO,
    and Random Search.
==============================================================================
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


# ==============================================================================
# 1. Mathematical Utility Functions
# ==============================================================================

def compute_clerc_constriction(phi: float = 4.10) -> float:
    """
    Computes Maurice Clerc's constriction factor chi (Clerc & Kennedy, 2002).
      chi = 2 / | 2 - phi - sqrt(phi^2 - 4 * phi) |
    Requires phi > 4.0 for stable convergence.
    """
    if phi <= 4.0:
        raise ValueError(f"Clerc constriction requires phi > 4.0 for stability, got phi={phi}")
    discriminant = phi * phi - 4.0 * phi
    denom = abs(2.0 - phi - math.sqrt(discriminant))
    return 2.0 / denom


def compute_comprehensive_learning_probabilities(n_particles: int) -> np.ndarray:
    """
    Computes exemplar learning probability Pc_i for each particle i in {0, ..., N_p - 1}
    (Liang et al., 2006, Eq. 4):
      Pc_i = 0.05 + 0.45 * (exp(10 * i / (N_p - 1)) - 1) / (exp(10) - 1)
    Ensures Pc_0 = 0.05, Pc_{N_p-1} = 0.50, and strict monotonic increase.
    """
    if n_particles <= 1:
        return np.array([0.05], dtype=np.float64)
    exp10_minus_1 = math.exp(10.0) - 1.0
    pcs = np.empty(n_particles, dtype=np.float64)
    for i in range(n_particles):
        ratio = (math.exp(10.0 * i / (n_particles - 1)) - 1.0) / exp10_minus_1
        pcs[i] = 0.05 + 0.45 * ratio
    return pcs


def compute_population_diversity(
    positions: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
) -> float:
    """
    Computes normalized population diversity S(t):
      S(t) = (1 / (N_p * |L|)) * sum_{i=1}^{N_p} sqrt(sum_{d=1}^D (X_{i,d} - \\bar{X}_d)^2)
    where |L| = sqrt(sum_{d=1}^D (ub_d - lb_d)^2).
    """
    n_particles, dim = positions.shape
    if n_particles <= 1:
        return 0.0
    hyper_diagonal = float(np.sqrt(np.sum((ub - lb) ** 2)))
    if hyper_diagonal < 1e-12:
        return 0.0
    centroid = np.mean(positions, axis=0)  # shape (dim,)
    distances = np.sqrt(np.sum((positions - centroid) ** 2, axis=1))  # shape (N_p,)
    return float(np.sum(distances) / (n_particles * hyper_diagonal))


# ==============================================================================
# 2. Base Swarm Optimizer Class
# ==============================================================================

class BaseSwarmOptimizer(ABC):
    """
    Abstract base class providing common swarm lifecycle, state management,
    boundary enforcement, history tracking, and evaluation budget instrumentation.
    """

    def __init__(
        self,
        n_particles: int,
        n_iterations: int,
        lb: Sequence[float],
        ub: Sequence[float],
        seed: int = 42,
    ) -> None:
        self.n_particles = int(n_particles)
        self.n_iterations = int(n_iterations)
        self.lb = np.array(lb, dtype=np.float64)
        self.ub = np.array(ub, dtype=np.float64)

        if len(self.lb) != len(self.ub):
            raise ValueError(f"lb and ub dimensions mismatch: {len(self.lb)} vs {len(self.ub)}")
        if np.any(self.lb >= self.ub):
            raise ValueError("All lb values must be strictly less than ub values")

        self.dim = len(self.lb)
        self.seed = int(seed)
        self.rng = np.random.RandomState(seed)

        # Maximum velocity per dimension: 20% of dynamic range
        self.v_max = 0.20 * (self.ub - self.lb)

        # Swarm positions and velocities
        self.positions = np.zeros((self.n_particles, self.dim), dtype=np.float64)
        self.velocities = np.zeros((self.n_particles, self.dim), dtype=np.float64)

        # Best memories
        self.pbest_positions = np.zeros((self.n_particles, self.dim), dtype=np.float64)
        self.pbest_fitness = np.full(self.n_particles, fill_value=np.inf, dtype=np.float64)
        self.gbest_position = np.zeros(self.dim, dtype=np.float64)
        self.gbest_fitness = float("inf")

        # Telemetry
        self.history: List[Dict[str, Any]] = []
        self.total_evaluations: int = 0
        self._initialized: bool = False

    def init_swarm(self, fitness_fn: Optional[Callable[[np.ndarray], float]] = None) -> None:
        """
        Initializes particle positions uniformly in [lb, ub], velocities in [-v_max, v_max],
        and if fitness_fn is provided, evaluates generation-0 fitness to populate pbest/gbest.
        """
        for d in range(self.dim):
            self.positions[:, d] = self.rng.uniform(self.lb[d], self.ub[d], size=self.n_particles)
            self.velocities[:, d] = self.rng.uniform(-self.v_max[d], self.v_max[d], size=self.n_particles)

        self.pbest_positions = np.copy(self.positions)
        self.pbest_fitness = np.full(self.n_particles, fill_value=np.inf, dtype=np.float64)
        self.gbest_fitness = float("inf")
        self.history = []
        self.total_evaluations = 0

        if fitness_fn is not None:
            self._evaluate_initial_swarm(fitness_fn)

        self._initialized = True

    def _evaluate_initial_swarm(self, fitness_fn: Callable[[np.ndarray], float]) -> None:
        """Evaluates initial positions to establish valid finite pbest and gbest."""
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

    def compute_diversity(self) -> float:
        """Returns the current population diversity metric S(t)."""
        return compute_population_diversity(self.positions, self.lb, self.ub)

    def clamp_positions_and_velocities(self, i: int) -> None:
        """
        Clamps velocity to [-v_max, v_max] and position to [lb, ub].
        Damps outward velocity to 0.0 on boundary collision.
        """
        for d in range(self.dim):
            # Clamp velocity
            self.velocities[i, d] = np.clip(self.velocities[i, d], -self.v_max[d], self.v_max[d])
            # Check proposed position
            new_pos = self.positions[i, d] + self.velocities[i, d]
            if new_pos < self.lb[d]:
                self.positions[i, d] = self.lb[d]
                self.velocities[i, d] = 0.0  # Zero out velocity on boundary hit
            elif new_pos > self.ub[d]:
                self.positions[i, d] = self.ub[d]
                self.velocities[i, d] = 0.0  # Zero out velocity on boundary hit
            else:
                self.positions[i, d] = new_pos

    @abstractmethod
    def step(self, fitness_fn: Callable[[np.ndarray], float]) -> float:
        """Executes one generation iteration and returns the updated gbest_fitness."""
        pass

    def optimize(
        self,
        fitness_fn: Callable[[np.ndarray], float],
        verbose: bool = False,
    ) -> Tuple[np.ndarray, float]:
        """
        Executes the full optimization process across n_iterations.
        Returns: (gbest_position, gbest_fitness)
        """
        if not self._initialized:
            self.init_swarm(fitness_fn)
        elif len(self.history) == 0:
            self._evaluate_initial_swarm(fitness_fn)
            if hasattr(self, "_select_all_exemplars"):
                getattr(self, "_select_all_exemplars")()

        for it in range(1, self.n_iterations + 1):
            gbest = self.step(fitness_fn)
            if verbose:
                div = self.history[-1]["diversity"]
                print(
                    f"[{self.__class__.__name__} Gen {it}/{self.n_iterations}] "
                    f"gbest: {gbest:.6f} | diversity: {div:.4f} | evals: {self.total_evaluations}"
                )

        return self.gbest_position.copy(), float(self.gbest_fitness)

    def get_history_df(self) -> pd.DataFrame:
        """Returns optimization telemetry as a pandas DataFrame."""
        return pd.DataFrame(self.history)


# ==============================================================================
# 3. Canonical CLPSO (Liang et al., 2006; Clerc & Kennedy, 2002)
# ==============================================================================

class CanonicalCLPSO(BaseSwarmOptimizer):
    """
    Canonical Comprehensive Learning Particle Swarm Optimizer.

    Key algorithmic pillars:
      1. Single-exemplar velocity update: V = chi * (V + c * r * (pbest_exemplar - X))
      2. Comprehensive learning probability Pc_i monotonic in [0.05, 0.50].
      3. Dimension-wise tournament selection between two candidates based on pbest fitness.
      4. Stagnation counter stag_i with refresh gap m in {2, 3}.
      5. Self-learning guard forcing at least one foreign exemplar when N_p > 1.
    """

    def __init__(
        self,
        n_particles: int = 20,
        n_iterations: int = 30,
        lb: Sequence[float] = None,
        ub: Sequence[float] = None,
        c: float = 1.49618,
        phi: float = 4.10,
        refresh_gap: int = 3,
        seed: int = 42,
    ) -> None:
        if lb is None or ub is None:
            raise ValueError("lb and ub must be provided")
        super().__init__(n_particles, n_iterations, lb, ub, seed)
        self.c = float(c)
        self.phi = float(phi)
        self.chi = compute_clerc_constriction(self.phi)
        self.refresh_gap = int(refresh_gap)

        if self.refresh_gap < 1:
            raise ValueError(f"refresh_gap must be >= 1, got {self.refresh_gap}")

        # Learning probabilities
        self.pc = compute_comprehensive_learning_probabilities(self.n_particles)

        # Exemplar index matrix: exemplars[i, d] in {0, ..., n_particles - 1}
        self.exemplars = np.zeros((self.n_particles, self.dim), dtype=np.int32)
        # Stagnation counter per particle
        self.stagnation_counts = np.zeros(self.n_particles, dtype=np.int32)

    def init_swarm(self, fitness_fn: Optional[Callable[[np.ndarray], float]] = None) -> None:
        """Initializes swarm and constructs initial exemplars after fitness evaluation."""
        super().init_swarm(fitness_fn)
        self.stagnation_counts.fill(0)
        # Select exemplars ONLY if initial fitnesses have been evaluated
        if fitness_fn is not None and not np.all(np.isinf(self.pbest_fitness)):
            self._select_all_exemplars()

    def _select_exemplar_for_particle(self, particle_idx: int) -> np.ndarray:
        """
        Executes dimension-wise tournament selection for particle_idx:
          For dimension d:
            r ~ U(0, 1)
            if r < Pc[i]:
              Draw p1, p2 uniformly without replacement.
              Winner with lower pbest_fitness is assigned as exemplar.
            else:
              Assign particle_idx itself.
          Guard: If all dimensions choose particle_idx, force one random dimension
                 to learn from another particle.
        """
        exemplar_vec = np.full(self.dim, fill_value=particle_idx, dtype=np.int32)

        for d in range(self.dim):
            if self.rng.rand() < self.pc[particle_idx]:
                if self.n_particles > 1:
                    candidates = self.rng.choice(self.n_particles, size=2, replace=False)
                    p1, p2 = candidates[0], candidates[1]
                    if self.pbest_fitness[p1] <= self.pbest_fitness[p2]:
                        exemplar_vec[d] = p1
                    else:
                        exemplar_vec[d] = p2
                else:
                    exemplar_vec[d] = particle_idx
            else:
                exemplar_vec[d] = particle_idx

        # Guard against 100% self-learning when N_p > 1
        if self.n_particles > 1 and np.all(exemplar_vec == particle_idx):
            rand_dim = self.rng.randint(0, self.dim)
            other_particles = [p for p in range(self.n_particles) if p != particle_idx]
            if len(other_particles) >= 2:
                p1, p2 = self.rng.choice(other_particles, size=2, replace=False)
                exemplar_vec[rand_dim] = p1 if self.pbest_fitness[p1] <= self.pbest_fitness[p2] else p2
            else:
                exemplar_vec[rand_dim] = other_particles[0]

        return exemplar_vec

    def _select_all_exemplars(self) -> None:
        """Regenerates exemplar vectors for all particles."""
        for i in range(self.n_particles):
            self.exemplars[i] = self._select_exemplar_for_particle(i)

    def step(self, fitness_fn: Callable[[np.ndarray], float]) -> float:
        """
        Performs one generation step:
          1. Evaluate all particles, update pbest, gbest, and stagnation counters.
          2. Refresh exemplars for particles where stag_i >= refresh_gap.
          3. Update velocities via canonical single exemplar equation.
          4. Update and clamp positions.
        """
        if not self._initialized:
            self.init_swarm(fitness_fn)
        elif len(self.history) == 0:
            self._evaluate_initial_swarm(fitness_fn)
            self._select_all_exemplars()

        current_fitnesses = []
        for i in range(self.n_particles):
            fit = float(fitness_fn(self.positions[i]))
            self.total_evaluations += 1
            current_fitnesses.append(fit)

            # Update personal best & stagnation counter
            if fit < self.pbest_fitness[i]:
                self.pbest_fitness[i] = fit
                self.pbest_positions[i] = np.copy(self.positions[i])
                self.stagnation_counts[i] = 0
            else:
                self.stagnation_counts[i] += 1

            # Update global best
            if fit < self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_position = np.copy(self.positions[i])

        # Refresh exemplars for stagnant particles
        for i in range(self.n_particles):
            if self.stagnation_counts[i] >= self.refresh_gap:
                self.exemplars[i] = self._select_exemplar_for_particle(i)
                self.stagnation_counts[i] = 0

        # Record generation telemetry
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

        # Velocity and position update: SINGLE EXEMPLAR TERM
        for i in range(self.n_particles):
            for d in range(self.dim):
                ex_idx = self.exemplars[i, d]
                pbest_ex_d = self.pbest_positions[ex_idx, d]
                curr_x_d = self.positions[i, d]

                r = self.rng.rand()
                # Canonical velocity update with Clerc constriction
                v_new = self.chi * (self.velocities[i, d] + self.c * r * (pbest_ex_d - curr_x_d))
                self.velocities[i, d] = v_new

            # Position update with velocity and boundary clamping
            self.clamp_positions_and_velocities(i)

        return self.gbest_fitness


# ==============================================================================
# 4. Standard PSO (Clerc & Kennedy, 2002)
# ==============================================================================

class StandardPSO(BaseSwarmOptimizer):
    """
    Standard Particle Swarm Optimizer with Clerc Constriction Factor (phi=4.10, c1=c2=2.05).
    Features dual cognitive (pbest) and social (gbest) acceleration attractors.
    """

    def __init__(
        self,
        n_particles: int = 20,
        n_iterations: int = 30,
        lb: Sequence[float] = None,
        ub: Sequence[float] = None,
        c1: float = 2.05,
        c2: float = 2.05,
        phi: float = 4.10,
        seed: int = 42,
    ) -> None:
        if lb is None or ub is None:
            raise ValueError("lb and ub must be provided")
        super().__init__(n_particles, n_iterations, lb, ub, seed)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.phi = float(phi)
        self.chi = compute_clerc_constriction(self.phi)

    def step(self, fitness_fn: Callable[[np.ndarray], float]) -> float:
        if not self._initialized:
            self.init_swarm(fitness_fn)
        elif len(self.history) == 0:
            self._evaluate_initial_swarm(fitness_fn)

        current_fitnesses = []
        for i in range(self.n_particles):
            fit = float(fitness_fn(self.positions[i]))
            self.total_evaluations += 1
            current_fitnesses.append(fit)

            if fit < self.pbest_fitness[i]:
                self.pbest_fitness[i] = fit
                self.pbest_positions[i] = np.copy(self.positions[i])

            if fit < self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_position = np.copy(self.positions[i])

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

        for i in range(self.n_particles):
            for d in range(self.dim):
                r1 = self.rng.rand()
                r2 = self.rng.rand()
                pbest_d = self.pbest_positions[i, d]
                gbest_d = self.gbest_position[d]
                curr_d = self.positions[i, d]

                v_new = self.chi * (
                    self.velocities[i, d]
                    + self.c1 * r1 * (pbest_d - curr_d)
                    + self.c2 * r2 * (gbest_d - curr_d)
                )
                self.velocities[i, d] = v_new

            self.clamp_positions_and_velocities(i)

        return self.gbest_fitness


# ==============================================================================
# 5. Linearly Decreasing Weight PSO (Shi & Eberhart, 1998)
# ==============================================================================

class LDWPSO(BaseSwarmOptimizer):
    """
    Linearly Decreasing Inertia Weight PSO (Shi & Eberhart, 1998).
    w(t) decreases linearly from w_max=0.9 to w_min=0.4 across generations.
    """

    def __init__(
        self,
        n_particles: int = 20,
        n_iterations: int = 30,
        lb: Sequence[float] = None,
        ub: Sequence[float] = None,
        w_max: float = 0.90,
        w_min: float = 0.40,
        c1: float = 2.00,
        c2: float = 2.00,
        seed: int = 42,
    ) -> None:
        if lb is None or ub is None:
            raise ValueError("lb and ub must be provided")
        super().__init__(n_particles, n_iterations, lb, ub, seed)
        self.w_max = float(w_max)
        self.w_min = float(w_min)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.current_iter = 0

    def step(self, fitness_fn: Callable[[np.ndarray], float]) -> float:
        if not self._initialized:
            self.init_swarm(fitness_fn)
        elif len(self.history) == 0:
            self._evaluate_initial_swarm(fitness_fn)

        self.current_iter += 1
        # Compute linearly decreasing inertia weight w(t)
        progress = min(1.0, self.current_iter / max(1, self.n_iterations))
        w = self.w_max - progress * (self.w_max - self.w_min)

        current_fitnesses = []
        for i in range(self.n_particles):
            fit = float(fitness_fn(self.positions[i]))
            self.total_evaluations += 1
            current_fitnesses.append(fit)

            if fit < self.pbest_fitness[i]:
                self.pbest_fitness[i] = fit
                self.pbest_positions[i] = np.copy(self.positions[i])

            if fit < self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_position = np.copy(self.positions[i])

        div = self.compute_diversity()
        self.history.append({
            "iteration": len(self.history),
            "gbest_fitness": float(self.gbest_fitness),
            "gbest_position": self.gbest_position.copy().tolist(),
            "mean_fitness": float(np.mean(current_fitnesses)),
            "min_fitness": float(np.min(current_fitnesses)),
            "diversity": div,
            "evaluations": self.total_evaluations,
            "inertia_w": w,
        })

        for i in range(self.n_particles):
            for d in range(self.dim):
                r1 = self.rng.rand()
                r2 = self.rng.rand()
                pbest_d = self.pbest_positions[i, d]
                gbest_d = self.gbest_position[d]
                curr_d = self.positions[i, d]

                v_new = (
                    w * self.velocities[i, d]
                    + self.c1 * r1 * (pbest_d - curr_d)
                    + self.c2 * r2 * (gbest_d - curr_d)
                )
                self.velocities[i, d] = v_new

            self.clamp_positions_and_velocities(i)

        return self.gbest_fitness


# ==============================================================================
# 6. Random Search Baseline (Exact Evaluation Budget Parity)
# ==============================================================================

class RandomSearch(BaseSwarmOptimizer):
    """
    Uniform Random Search baseline operating under the exact same evaluation budget
    (n_particles * n_iterations function evaluations).
    Evaluated in batches of n_particles per iteration to log comparable diversity and
    best-so-far convergence curves.
    """

    def __init__(
        self,
        n_particles: int = 20,
        n_iterations: int = 30,
        lb: Sequence[float] = None,
        ub: Sequence[float] = None,
        seed: int = 42,
    ) -> None:
        if lb is None or ub is None:
            raise ValueError("lb and ub must be provided")
        super().__init__(n_particles, n_iterations, lb, ub, seed)

    def step(self, fitness_fn: Callable[[np.ndarray], float]) -> float:
        if not self._initialized:
            self.init_swarm(fitness_fn)
        elif len(self.history) == 0:
            self._evaluate_initial_swarm(fitness_fn)

        # Sample n_particles uniformly in [lb, ub]
        for d in range(self.dim):
            self.positions[:, d] = self.rng.uniform(self.lb[d], self.ub[d], size=self.n_particles)

        current_fitnesses = []
        for i in range(self.n_particles):
            fit = float(fitness_fn(self.positions[i]))
            self.total_evaluations += 1
            current_fitnesses.append(fit)

            if fit < self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_position = np.copy(self.positions[i])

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
