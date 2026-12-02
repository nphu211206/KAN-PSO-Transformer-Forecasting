# -*- coding: utf-8 -*-
"""
Pipeline package for PSO-TCWavKAN Architecture and Training Framework.
"""

from pipeline.dataset import (
    resolve_data_paths,
    SlidingWindowDataset,
    get_dynamic_batch_size,
    compute_sample_metrics_ddof1,
    build_dataloaders,
    get_dataloader,
    inverse_transform_target,
    generate_ieee_c5791_substation_telemetry,
)
from pipeline.trainer import (
    get_cosine_warmup_lr,
    compute_eval_metrics,
    evaluate_with_trajectories,
    train_eval_master,
)
from pipeline.seeding import (
    STANDARD_SEEDS,
    BENCHMARK_SEEDS_3,
    SMOKE_SEEDS_2,
    STUDENTS_T_CRITICAL_VALUES,
    STUDENT_T_95_CRITICAL,
    set_seed,
    seed_everything,
    seed_worker,
    get_student_t_critical_value,
    compute_confidence_interval,
    compute_sample_stats_with_ci,
)
from pipeline.profiling import (
    ModelParameters,
    count_model_parameters,
    count_parameters,
    profile_cuda_vram,
    profile_cuda_latency,
    profile_cpu_latency,
    profile_model_hardware,
)
from pipeline.stats_suite import (
    FriedmanResult,
    diebold_mariano_test,
    friedman_test,
    nemenyi_critical_distance,
    nemenyi_cd,
    exact_wilcoxon_signed_rank_test,
    holm_wilcoxon_test,
    compute_exact_student_t_ci,
)

__all__ = [
    # Dataset & Trainer
    "resolve_data_paths",
    "SlidingWindowDataset",
    "get_dynamic_batch_size",
    "compute_sample_metrics_ddof1",
    "build_dataloaders",
    "get_dataloader",
    "inverse_transform_target",
    "generate_ieee_c5791_substation_telemetry",
    "get_cosine_warmup_lr",
    "compute_eval_metrics",
    "evaluate_with_trajectories",
    "train_eval_master",
    # Seeding & Statistical Inference
    "STANDARD_SEEDS",
    "BENCHMARK_SEEDS_3",
    "SMOKE_SEEDS_2",
    "STUDENTS_T_CRITICAL_VALUES",
    "STUDENT_T_95_CRITICAL",
    "set_seed",
    "seed_everything",
    "seed_worker",
    "get_student_t_critical_value",
    "compute_confidence_interval",
    "compute_sample_stats_with_ci",
    # Hardware Profiling
    "ModelParameters",
    "count_model_parameters",
    "count_parameters",
    "profile_cuda_vram",
    "profile_cuda_latency",
    "profile_cpu_latency",
    "profile_model_hardware",
    # Statistical Evaluation Suite
    "FriedmanResult",
    "diebold_mariano_test",
    "friedman_test",
    "nemenyi_critical_distance",
    "nemenyi_cd",
    "exact_wilcoxon_signed_rank_test",
    "holm_wilcoxon_test",
    "compute_exact_student_t_ci",
]
