# -*- coding: utf-8 -*-
"""
==============================================================================
optim — Bilevel Swarm Optimization & Metaheuristics Package
==============================================================================
Milestone M2: Bilevel Swarm Optimization & Metaheuristic Scientists
Target Publication: Neural Computing and Applications (Springer Nature NCAA, Q1)

Components:
  1. Canonical CLPSO (Liang et al., 2006; Clerc & Kennedy, 2002) & Baselines:
     - CanonicalCLPSO, StandardPSO, LDWPSO, RandomSearch, BaseSwarmOptimizer
     - compute_clerc_constriction, compute_comprehensive_learning_probabilities,
       compute_population_diversity
  2. Bilevel Search Space & Structural Optimizer:
     - StructuralHyperparameters, BilevelSearchSpace, BilevelOptimizer,
       eval_surrogate_fitness, build_tcwavkan_from_theta
  3. Leak-Free Surrogate Train/Validation Partitioning:
     - SurrogateWindowDataset, make_leak_free_surrogate_indices,
       make_surrogate_dataloaders
==============================================================================
"""

from optim.canonical_clpso import (
    BaseSwarmOptimizer,
    CanonicalCLPSO,
    LDWPSO,
    RandomSearch,
    StandardPSO,
    compute_clerc_constriction,
    compute_comprehensive_learning_probabilities,
    compute_population_diversity,
)
from optim.bilevel_optimizer import (
    BilevelOptimizer,
    BilevelSearchSpace,
    StructuralHyperparameters,
    build_tcwavkan_from_theta,
    eval_surrogate_fitness,
)
from optim.surrogate_split import (
    SurrogateWindowDataset,
    make_leak_free_surrogate_indices,
    make_surrogate_dataloaders,
)

# Backwards compatibility with legacy scripts
try:
    from optim.clpso_surrogate import (
        CLPSOSwarm,
        CosineWarmupScheduler,
        ETTData,
        eval_particle_fitness,
        get_cosine_warmup_lr,
        get_dynamic_batch_size,
        make_canonical_surrogate_split,
        make_surrogate_loaders,
    )
except ImportError:
    pass

__all__ = [
    # Canonical CLPSO & Swarm Baselines
    "BaseSwarmOptimizer",
    "CanonicalCLPSO",
    "StandardPSO",
    "LDWPSO",
    "RandomSearch",
    "compute_clerc_constriction",
    "compute_comprehensive_learning_probabilities",
    "compute_population_diversity",
    # Bilevel Structural Optimization
    "StructuralHyperparameters",
    "BilevelSearchSpace",
    "BilevelOptimizer",
    "eval_surrogate_fitness",
    "build_tcwavkan_from_theta",
    # Leak-Free Surrogate Split
    "SurrogateWindowDataset",
    "make_leak_free_surrogate_indices",
    "make_surrogate_dataloaders",
]
