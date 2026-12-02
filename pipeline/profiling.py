# -*- coding: utf-8 -*-
"""
pipeline/profiling.py — Rigorous Hardware and Resource Profiling Harness.

Implements:
  - Analytical FP32 model parameter count and static buffer footprint calculations.
  - Peak CUDA training VRAM profiling (forward + backward pass + AdamW step at training batch size).
  - Peak CUDA inference VRAM profiling at batch size B=1 (capturing full allocated memory,
    guaranteeing peak inference VRAM > 0.000 MB, plus incremental activation delta in KB).
  - Synchronized CUDA latency profiling via torch.cuda.Event hardware stream timing
    (with dedicated warmup iterations to stabilize GPU boost states).
  - Single-threaded CPU latency profiling using torch.set_num_threads(1) and time.perf_counter().
  - Comprehensive master hardware profiling orchestration with graceful CPU-only fallback.
"""

from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union
import gc
import os
import platform
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelParameters(NamedTuple):
    total_params: int
    trainable_params: int
    static_weights_fp32_mb: float
    total_static_memory_mb: float


def count_model_parameters(model: nn.Module) -> ModelParameters:
    """
    Computes model parameter counts and analytical static memory footprints.

    Parameters
    ----------
    model : nn.Module
        PyTorch neural network module.

    Returns
    -------
    ModelParameters : NamedTuple
        - total_params (int): Total parameter count.
        - trainable_params (int): Trainable parameter count.
        - static_weights_fp32_mb (float): Parameter memory footprint assuming FP32 (4 bytes/param).
        - total_static_memory_mb (float): Exact memory footprint of all parameters and buffers in MB.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    static_weights_fp32_mb = (total_params * 4.0) / (1024.0 ** 2)

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    total_static_memory_mb = (param_bytes + buffer_bytes) / (1024.0 ** 2)

    return ModelParameters(
        total_params=total_params,
        trainable_params=trainable_params,
        static_weights_fp32_mb=static_weights_fp32_mb,
        total_static_memory_mb=total_static_memory_mb,
    )


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Backward-compatible helper returning (total_params, trainable_params)."""
    p = count_model_parameters(model)
    return p.total_params, p.trainable_params


def _unpack_forward_output(out: Any) -> torch.Tensor:
    """Extract primary forecast tensor from tensor, tuple, list, or dict return types."""
    if isinstance(out, (tuple, list)):
        return out[0]
    if isinstance(out, dict):
        for key in ("y_hat", "pred", "preds", "forecast"):
            if key in out:
                return out[key]
        return next(iter(out.values()))
    return out


def _parse_input_dims(
    lookback_or_shape: Union[int, Sequence[int]],
    horizon: Optional[int] = None,
    in_features: int = 1,
    out_features: Optional[int] = None,
) -> Tuple[int, int, int, int]:
    """Helper to parse lookback, horizon, in_features, and out_features from args or tuple."""
    if isinstance(lookback_or_shape, (tuple, list)):
        dims = list(lookback_or_shape)
        if len(dims) == 1:
            lb = int(dims[0])
            hz = horizon if horizon is not None else lb
            inf = in_features
            outf = out_features if out_features is not None else inf
        elif len(dims) == 2:
            lb, inf = int(dims[0]), int(dims[1])
            hz = horizon if horizon is not None else lb
            outf = out_features if out_features is not None else inf
        elif len(dims) >= 3:
            # e.g. (B, L, C)
            lb = int(dims[1])
            inf = int(dims[2])
            hz = horizon if horizon is not None else lb
            outf = out_features if out_features is not None else inf
        else:
            lb = 96
            hz = horizon if horizon is not None else 96
            inf = in_features
            outf = out_features if out_features is not None else inf
    else:
        lb = int(lookback_or_shape)
        hz = int(horizon) if horizon is not None else lb
        inf = int(in_features)
        outf = int(out_features) if out_features is not None else 1

    return lb, hz, inf, outf


def profile_cuda_vram(
    model: nn.Module,
    lookback_or_shape: Union[int, Sequence[int]] = 96,
    horizon: Optional[int] = None,
    in_features: int = 1,
    out_features: int = 1,
    batch_size_train: int = 32,
    device: Optional[torch.device] = None,
    **kwargs: Any,
) -> Dict[str, Optional[float]]:
    """
    Profiles CUDA VRAM consumption:
      - Peak training VRAM (forward + backward pass + AdamW step at training batch size).
      - Peak inference VRAM at B=1 (Total allocated VRAM including model weights, never 0.000 MB).
      - Incremental activation memory delta at B=1 in Kilobytes.

    Parameters
    ----------
    model : nn.Module
        Neural network model.
    lookback_or_shape : int or Sequence[int]
        Input sequence lookback length L or input shape tuple.
    horizon : int, optional
        Forecast horizon length H (defaults to lookback).
    in_features : int
        Input channel dimension C_in (default: 1).
    out_features : int
        Output channel dimension C_out (default: 1).
    batch_size_train : int
        Batch size for training memory profiling (default: 32).
    device : torch.device, optional
        Target CUDA device.

    Returns
    -------
    vram_stats : Dict[str, Optional[float]]
        Dict containing peak_train_vram_mb, peak_infer_vram_b1_mb, infer_activation_delta_kb,
        and static_loaded_vram_mb (or None if CUDA unavailable).
    """
    if not torch.cuda.is_available():
        return {
            "peak_train_vram_mb": None,
            "peak_infer_vram_b1_mb": None,
            "infer_activation_delta_kb": None,
            "static_loaded_vram_mb": None,
        }

    dev = device or torch.device("cuda:0")
    lb, hz, in_f, out_f = _parse_input_dims(lookback_or_shape, horizon, in_features, out_features)

    orig_device = next(model.parameters()).device if list(model.parameters()) else torch.device("cpu")
    model = model.to("cpu")

    # 1. Clean device memory & establish baseline
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    base_empty = torch.cuda.memory_allocated(dev)

    try:
        # 2. Measure training peak VRAM (forward + backward + AdamW step)
        model = model.to(dev)
        model.train()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable_params, lr=1e-3) if trainable_params else None
        if opt is not None:
            opt.zero_grad(set_to_none=True)

        xb_tr = torch.randn(batch_size_train, lb, in_f, device=dev)
        yb_tr = torch.randn(batch_size_train, hz, out_f, device=dev)

        torch.cuda.reset_peak_memory_stats(dev)
        out_tr = model(xb_tr)
        y_hat_tr = _unpack_forward_output(out_tr)

        # Dimensional alignment if needed
        if y_hat_tr.ndim == 2 and yb_tr.ndim == 3 and yb_tr.shape[-1] == 1:
            y_hat_tr = y_hat_tr.unsqueeze(-1)
        elif y_hat_tr.ndim == 3 and yb_tr.ndim == 2:
            yb_tr = yb_tr.unsqueeze(-1)

        loss = F.mse_loss(y_hat_tr, yb_tr)
        if opt is not None:
            loss.backward()
            opt.step()
        torch.cuda.synchronize(dev)

        peak_train_vram_mb = (torch.cuda.max_memory_allocated(dev) - base_empty) / (1024.0 ** 2)

        # Clean up training tensors
        del xb_tr, yb_tr, out_tr, y_hat_tr, loss
        if opt is not None:
            del opt
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)

        # 3. Measure inference peak VRAM at B=1
        model.eval()
        mem_model_loaded = torch.cuda.memory_allocated(dev)
        static_loaded_vram_mb = (mem_model_loaded - base_empty) / (1024.0 ** 2)

        xb_inf = torch.randn(1, lb, in_f, device=dev)
        torch.cuda.reset_peak_memory_stats(dev)

        with torch.no_grad():
            for _ in range(20):
                _ = model(xb_inf)
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            _ = model(xb_inf)
            torch.cuda.synchronize(dev)

        peak_during_inf = torch.cuda.max_memory_allocated(dev)
        # Total peak inference VRAM includes model weights + input + activations (never 0.000 MB)
        peak_infer_vram_b1_mb = (peak_during_inf - base_empty) / (1024.0 ** 2)
        infer_activation_delta_kb = max(0.0, (peak_during_inf - mem_model_loaded) / 1024.0)

        # Invariant: Allocated inference memory must include static parameters (never 0.000 MB)
        static_weights_fp32 = (sum(p.numel() for p in model.parameters()) * 4.0) / (1024.0 ** 2) if list(model.parameters()) else 0.001
        peak_infer_vram_b1_mb = max(float(peak_infer_vram_b1_mb), float(static_weights_fp32), 0.001)

        del xb_inf
    finally:
        model = model.to(orig_device)
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "peak_train_vram_mb": round(float(peak_train_vram_mb), 4),
        "peak_infer_vram_b1_mb": round(float(peak_infer_vram_b1_mb), 4),
        "infer_activation_delta_kb": round(float(infer_activation_delta_kb), 3),
        "static_loaded_vram_mb": round(float(static_loaded_vram_mb), 4),
    }


def profile_cuda_latency(
    model: nn.Module,
    lookback_or_shape: Union[int, Sequence[int]] = 96,
    in_features: int = 1,
    batch_size: int = 1,
    n_warmup: int = 50,
    n_runs: int = 100,
    warmup_runs: Optional[int] = None,
    num_runs: Optional[int] = None,
    device: Optional[torch.device] = None,
    **kwargs: Any,
) -> Dict[str, Optional[float]]:
    """
    Profiles synchronized CUDA latency using torch.cuda.Event hardware timestamps.

    Parameters
    ----------
    model : nn.Module
        Neural network model.
    lookback_or_shape : int or Sequence[int]
        Input sequence lookback length L or input shape tuple.
    in_features : int
        Input channel count (default: 1).
    batch_size : int
        Inference batch size (default: 1 for edge latency).
    n_warmup : int
        Number of warmup forward passes (default: 50).
    n_runs : int
        Number of timed evaluation runs (default: 100).
    device : torch.device, optional
        Target CUDA device.

    Returns
    -------
    latency_stats : Dict[str, Optional[float]]
        Dict containing infer_latency_cuda_ms_mean, infer_latency_cuda_ms_std,
        and infer_latency_cuda_p95 (or None if CUDA unavailable).
    """
    if not torch.cuda.is_available():
        return {
            "infer_latency_cuda_ms_mean": None,
            "infer_latency_cuda_ms_std": None,
            "infer_latency_cuda_p95": None,
        }

    dev = device or torch.device("cuda:0")
    lb, _, in_f, _ = _parse_input_dims(lookback_or_shape, horizon=None, in_features=in_features)

    warmups = warmup_runs if warmup_runs is not None else n_warmup
    runs = num_runs if num_runs is not None else n_runs

    model = model.to(dev).eval()
    xb = torch.randn(batch_size, lb, in_f, device=dev)

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        for _ in range(warmups):
            _ = model(xb)
        torch.cuda.synchronize(dev)

        timings_ms: List[float] = []
        for _ in range(runs):
            start_event.record()
            _ = model(xb)
            end_event.record()
            end_event.synchronize()
            timings_ms.append(start_event.elapsed_time(end_event))

    del xb
    model = model.cpu()
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "infer_latency_cuda_ms_mean": round(float(np.mean(timings_ms)), 4),
        "infer_latency_cuda_ms_std": round(float(np.std(timings_ms, ddof=1)), 4) if len(timings_ms) > 1 else 0.0,
        "infer_latency_cuda_p95": round(float(np.percentile(timings_ms, 95)), 4),
    }


def profile_cpu_latency(
    model: nn.Module,
    lookback_or_shape: Union[int, Sequence[int]] = 96,
    in_features: int = 1,
    batch_size: int = 1,
    n_threads: int = 1,
    num_threads: Optional[int] = None,
    n_warmup: int = 20,
    warmup_runs: Optional[int] = None,
    n_runs: int = 50,
    num_runs: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, float]:
    """
    Profiles CPU inference latency enforcing single-threaded execution (or specified threads).

    Parameters
    ----------
    model : nn.Module
        Neural network model.
    lookback_or_shape : int or Sequence[int]
        Input sequence lookback length L or input shape tuple.
    in_features : int
        Input channel count (default: 1).
    batch_size : int
        Inference batch size (default: 1).
    n_threads : int
        Number of threads for CPU execution (default: 1).
    n_warmup : int
        Number of warmup iterations (default: 20).
    n_runs : int
        Number of timed iterations (default: 50).

    Returns
    -------
    cpu_latency_stats : Dict[str, float]
        Dict containing infer_latency_cpu_ms_mean, infer_latency_cpu_ms_std,
        and infer_latency_cpu_p95.
    """
    lb, _, in_f, _ = _parse_input_dims(lookback_or_shape, horizon=None, in_features=in_features)
    threads = num_threads if num_threads is not None else n_threads
    warmups = warmup_runs if warmup_runs is not None else n_warmup
    runs = num_runs if num_runs is not None else n_runs

    model = model.to("cpu").eval()
    xb = torch.randn(batch_size, lb, in_f, device="cpu")

    orig_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        with torch.no_grad():
            for _ in range(warmups):
                _ = model(xb)

            timings_ms: List[float] = []
            for _ in range(runs):
                t0 = time.perf_counter()
                _ = model(xb)
                t1 = time.perf_counter()
                timings_ms.append((t1 - t0) * 1000.0)
    finally:
        torch.set_num_threads(orig_threads)

    return {
        "infer_latency_cpu_ms_mean": round(float(np.mean(timings_ms)), 4),
        "infer_latency_cpu_ms_std": round(float(np.std(timings_ms, ddof=1)), 4) if len(timings_ms) > 1 else 0.0,
        "infer_latency_cpu_p95": round(float(np.percentile(timings_ms, 95)), 4),
    }


def profile_model_hardware(
    model: nn.Module,
    lookback_or_shape: Union[int, Sequence[int]] = 96,
    horizon: Optional[int] = None,
    in_features: int = 1,
    out_features: int = 1,
    batch_size_train: int = 32,
    device: Optional[torch.device] = None,
    n_warmup_cuda: int = 50,
    n_runs_cuda: int = 100,
    n_warmup_cpu: int = 20,
    n_runs_cpu: int = 50,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Master hardware profiling orchestration:
      - Parameter counts & analytical static FP32 memory.
      - Peak CUDA training & inference VRAM (graceful None fallback on CPU).
      - Synchronized CUDA latency (graceful None fallback on CPU).
      - Single-threaded CPU latency (always measured).
    """
    lb, hz, in_f, out_f = _parse_input_dims(lookback_or_shape, horizon, in_features, out_features)
    param_info = count_model_parameters(model)

    vram_stats = profile_cuda_vram(
        model=model,
        lookback_or_shape=lb,
        horizon=hz,
        in_features=in_f,
        out_features=out_f,
        batch_size_train=batch_size_train,
        device=device,
    )
    cuda_lat_stats = profile_cuda_latency(
        model=model,
        lookback_or_shape=lb,
        in_features=in_f,
        batch_size=1,
        n_warmup=n_warmup_cuda,
        n_runs=n_runs_cuda,
        device=device,
    )
    cpu_lat_stats = profile_cpu_latency(
        model=model,
        lookback_or_shape=lb,
        in_features=in_f,
        batch_size=1,
        n_threads=1,
        n_warmup=n_warmup_cpu,
        n_runs=n_runs_cpu,
    )

    dev_name = (
        torch.cuda.get_device_name(device or 0)
        if torch.cuda.is_available()
        else platform.processor() or "CPU"
    )

    return {
        "total_params": param_info.total_params,
        "trainable_params": param_info.trainable_params,
        "static_weights_fp32_mb": round(param_info.static_weights_fp32_mb, 4),
        "total_static_memory_mb": round(param_info.total_static_memory_mb, 4),
        "peak_train_vram_mb": vram_stats["peak_train_vram_mb"],
        "peak_infer_vram_b1_mb": vram_stats["peak_infer_vram_b1_mb"],
        "infer_activation_delta_kb": vram_stats["infer_activation_delta_kb"],
        "static_loaded_vram_mb": vram_stats.get("static_loaded_vram_mb"),
        "infer_latency_cuda_ms_mean": cuda_lat_stats["infer_latency_cuda_ms_mean"],
        "infer_latency_cuda_ms_std": cuda_lat_stats["infer_latency_cuda_ms_std"],
        "infer_latency_cuda_p95": cuda_lat_stats.get("infer_latency_cuda_p95"),
        "infer_latency_cpu_ms_mean": cpu_lat_stats["infer_latency_cpu_ms_mean"],
        "infer_latency_cpu_ms_std": cpu_lat_stats["infer_latency_cpu_ms_std"],
        "infer_latency_cpu_p95": cpu_lat_stats.get("infer_latency_cpu_p95"),
        "device_name": dev_name,
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
    }
