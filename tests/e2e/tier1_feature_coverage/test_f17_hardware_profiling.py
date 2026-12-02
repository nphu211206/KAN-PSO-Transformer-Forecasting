# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f17_hardware_profiling.py
================================================================================
Feature 17: Hardware Profiling Harness & Edge Metrics (Tier 1 Coverage)
================================================================================
Implements 6 comprehensive opaque-box test cases for Feature 17:
  1. test_f17_analytical_parameter_and_static_fp32_memory:
     Verifies count_model_parameters calculates exact analytical parameter counts
     and FP32 static memory footprint matching (params * 4) / 1024^2.
  2. test_f17_peak_inference_vram_non_zero_invariant:
     Verifies non-zero peak inference VRAM invariant: peak inference VRAM at B=1
     must strictly exceed 0.05 MB (never 0.000 MB) when CUDA is available, or
     guarantee static memory allocation > 0.001 MB on CPU.
  3. test_f17_single_thread_cpu_latency_and_thread_restoration:
     Verifies profile_cpu_latency measures single-threaded CPU inference latency
     (n_threads=1) and safely restores the original PyTorch thread pool.
  4. test_f17_synchronized_cuda_latency_or_graceful_cpu_fallback:
     Verifies profile_cuda_latency executes synchronized GPU timing via CUDA events
     or provides clean graceful fallback on CPU-only local environments.
  5. test_f17_master_profiler_orchestration:
     Verifies master profile_model_hardware returns all required standardized schema fields.
  6. test_f17_edge_profile_csv_schema_and_integrity:
     Verifies schema, columns, and physical sanity of profiling records in EDGE_PROFILE.csv.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from pipeline.profiling import (
    count_model_parameters,
    profile_cpu_latency,
    profile_cuda_latency,
    profile_cuda_vram,
    profile_model_hardware,
)


# ==============================================================================
# Test 17.1: Analytical Parameter and Static FP32 Memory
# ==============================================================================
def test_f17_analytical_parameter_and_static_fp32_memory(
    model_factory,
    minimal_model_config: Dict[str, Any],
) -> None:
    """
    Verify that count_model_parameters calculates exact analytical parameter
    counts and FP32 static memory footprint matching (params * 4) / 1024^2.
    """
    # 1. Controlled linear layer: 10 in -> 5 out with bias = 55 parameters
    lin = nn.Linear(10, 5, bias=True)
    stats_lin = count_model_parameters(lin)

    assert stats_lin.total_params == 55, f"Expected 55 parameters, got: {stats_lin.total_params}"
    assert stats_lin.trainable_params == 55

    expected_fp32_mb = (55 * 4.0) / (1024.0 ** 2)
    assert abs(stats_lin.static_weights_fp32_mb - expected_fp32_mb) < 1e-6, (
        f"FP32 parameter memory mismatch: expected {expected_fp32_mb}, got {stats_lin.static_weights_fp32_mb}"
    )

    # 2. Complete forecasting model from factory
    model = model_factory(**minimal_model_config)
    raw_model = model._raw_model
    stats_model = count_model_parameters(raw_model)

    expected_total = sum(p.numel() for p in raw_model.parameters())
    assert stats_model.total_params == expected_total
    assert stats_model.total_static_memory_mb > 0.0


# ==============================================================================
# Test 17.2: Peak Inference VRAM Non-Zero Invariant
# ==============================================================================
def test_f17_peak_inference_vram_non_zero_invariant(
    model_factory,
    minimal_model_config: Dict[str, Any],
) -> None:
    """
    Verify the non-zero peak inference VRAM invariant: peak inference VRAM at B=1
    must strictly exceed 0.05 MB (never 0.000 MB) when CUDA is active, and verify
    non-zero static memory allocation on CPU.
    """
    model = model_factory(**minimal_model_config)
    raw_model = model._raw_model

    vram_stats = profile_cuda_vram(
        model=raw_model,
        lookback_or_shape=32,
        horizon=16,
        in_features=7,
        out_features=1,
        batch_size_train=2,
    )

    assert "peak_infer_vram_b1_mb" in vram_stats
    assert "infer_activation_delta_kb" in vram_stats

    if torch.cuda.is_available():
        peak_b1 = vram_stats["peak_infer_vram_b1_mb"]
        assert peak_b1 is not None
        assert peak_b1 > 0.05, (
            f"Peak inference VRAM at B=1 must strictly exceed 0.05 MB, got: {peak_b1} MB. "
            "Resolves legacy bug where baseline GPU memory was subtracted after model loading."
        )
        assert vram_stats["infer_activation_delta_kb"] >= 0.0
    else:
        # Graceful CPU fallback returns None for CUDA metrics without unhandled crash
        assert vram_stats["peak_infer_vram_b1_mb"] is None
        assert model.static_memory_mb > 0.001, (
            f"Analytical static memory must be positive, got: {model.static_memory_mb}"
        )


# ==============================================================================
# Test 17.3: Single-Thread CPU Latency & Thread Pool Restoration
# ==============================================================================
def test_f17_single_thread_cpu_latency_and_thread_restoration(
    model_factory,
    minimal_model_config: Dict[str, Any],
) -> None:
    """
    Verify that profile_cpu_latency measures CPU inference latency under
    single-threaded execution (n_threads=1) and safely restores the original thread pool.
    """
    orig_threads = torch.get_num_threads()

    model = model_factory(**minimal_model_config)
    raw_model = model._raw_model

    latency_stats = profile_cpu_latency(
        model=raw_model,
        lookback_or_shape=32,
        in_features=7,
        batch_size=1,
        n_threads=1,
        n_warmup=2,
        n_runs=5,
    )

    # Verify restoration of original PyTorch thread pool
    assert torch.get_num_threads() == orig_threads, (
        f"Thread pool not restored! Before: {orig_threads}, After: {torch.get_num_threads()}"
    )

    # Verify statistical sanity of measured latency
    mean_lat = latency_stats["infer_latency_cpu_ms_mean"]
    std_lat = latency_stats["infer_latency_cpu_ms_std"]
    p95_lat = latency_stats["infer_latency_cpu_p95"]

    assert mean_lat > 0.0, f"Mean CPU latency must be strictly positive, got {mean_lat}"
    assert std_lat >= 0.0, f"Standard deviation must be non-negative, got {std_lat}"
    assert p95_lat >= mean_lat, f"P95 latency ({p95_lat}) must be >= mean latency ({mean_lat})"


# ==============================================================================
# Test 17.4: Synchronized CUDA Latency or Graceful CPU Fallback
# ==============================================================================
def test_f17_synchronized_cuda_latency_or_graceful_cpu_fallback(
    model_factory,
    minimal_model_config: Dict[str, Any],
) -> None:
    """
    Verify that profile_cuda_latency executes synchronized GPU timing with
    torch.cuda.Event if CUDA is available, or provides clean graceful CPU fallback.
    """
    model = model_factory(**minimal_model_config)
    raw_model = model._raw_model

    lat_stats = profile_cuda_latency(
        model=raw_model,
        lookback_or_shape=32,
        in_features=7,
        batch_size=1,
        n_warmup=2,
        n_runs=5,
    )

    expected_keys = ["infer_latency_cuda_ms_mean", "infer_latency_cuda_ms_std", "infer_latency_cuda_p95"]
    for k in expected_keys:
        assert k in lat_stats, f"Missing key '{k}' in CUDA latency stats"

    if torch.cuda.is_available():
        assert lat_stats["infer_latency_cuda_ms_mean"] is not None
        assert lat_stats["infer_latency_cuda_ms_mean"] > 0.0
    else:
        assert lat_stats["infer_latency_cuda_ms_mean"] is None
        assert lat_stats["infer_latency_cuda_ms_std"] is None
        assert lat_stats["infer_latency_cuda_p95"] is None


# ==============================================================================
# Test 17.5: Master Profiler Orchestration Schema
# ==============================================================================
def test_f17_master_profiler_orchestration(
    model_factory,
    minimal_model_config: Dict[str, Any],
) -> None:
    """
    Verify that profile_model_hardware orchestrates end-to-end profiling and
    returns a complete standardized schema dictionary.
    """
    model = model_factory(**minimal_model_config)
    raw_model = model._raw_model

    results = profile_model_hardware(
        model=raw_model,
        lookback_or_shape=32,
        horizon=16,
        in_features=7,
        out_features=1,
        batch_size_train=2,
        n_warmup_cpu=2,
        n_runs_cpu=5,
    )

    required_schema = {
        "total_params",
        "trainable_params",
        "static_weights_fp32_mb",
        "total_static_memory_mb",
        "peak_train_vram_mb",
        "peak_infer_vram_b1_mb",
        "infer_activation_delta_kb",
        "infer_latency_cuda_ms_mean",
        "infer_latency_cpu_ms_mean",
        "device_name",
        "torch_version",
    }

    assert required_schema.issubset(set(results.keys())), (
        f"Missing schema fields: {required_schema - set(results.keys())}"
    )

    assert results["total_params"] > 0
    assert results["trainable_params"] > 0
    assert results["infer_latency_cpu_ms_mean"] > 0.0
    assert isinstance(results["device_name"], str)
    assert len(results["device_name"]) > 0


# ==============================================================================
# Test 17.6: EDGE_PROFILE.csv Schema and Integrity
# ==============================================================================
def test_f17_edge_profile_csv_schema_and_integrity(mock_kaggle_results_dir: Path) -> None:
    """
    Verify the schema, columns, and physical sanity of hardware profiling records
    in EDGE_PROFILE.csv.
    """
    edge_csv = mock_kaggle_results_dir / "EDGE_PROFILE.csv"
    assert edge_csv.exists(), f"EDGE_PROFILE.csv missing: {edge_csv}"

    df = pd.read_csv(edge_csv)
    assert len(df) >= 3, f"Expected at least 3 model profiling rows, got: {len(df)}"

    required_cols = {"model", "static_weight_mb", "peak_infer_vram_mb", "peak_train_vram_mb", "cuda_latency_ms", "cpu_latency_ms"}
    assert required_cols.issubset(set(df.columns)), (
        f"Missing required columns in EDGE_PROFILE.csv: {required_cols - set(df.columns)}"
    )

    # Invariant: Every neural architecture must have peak_infer_vram_mb > 0.05 MB (never 0.000 MB)
    for idx, row in df.iterrows():
        vram = row["peak_infer_vram_mb"]
        assert vram > 0.05, (
            f"Row {idx} ({row['model']}) has peak_infer_vram_mb={vram} <= 0.05 MB! "
            "Physical invariant violated (memory cannot be 0.000 MB)."
        )
        assert row["cpu_latency_ms"] > 0.0, f"CPU latency must be positive, got {row['cpu_latency_ms']}"
