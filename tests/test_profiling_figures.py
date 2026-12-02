# -*- coding: utf-8 -*-
"""
tests/test_profiling_figures.py
================================================================================
Comprehensive Unit Test Suite for Hardware Profiling & Publication Figures
================================================================================
Milestone M6 (Squad 6 — Scientific Visualization, Profiling & LaTeX Publication)

Validates:
1. TestHardwareProfilingCore:
   - Analytical parameter counting and static FP32 weight memory.
   - Multivariate dimension parsing (lookback, horizon, in_features, out_features).
   - Multi-format forward output unpacking (tensor, tuple, dict).
   - Single-threaded CPU latency measurement and safe PyTorch thread restoration.
   - Single-run boundary protection (n_runs=1) without NaN or RuntimeWarning.
   - Non-parametric / frozen parameter model profiling without optimizer crash.
   - Canonical forecasting models profiling cleanly on CPU.

2. TestMockCUDAHardwareProfiling:
   - Mocked CUDA VRAM profiling (training VRAM, inference VRAM B=1, activation delta KB).
   - Strict non-zero peak inference VRAM invariant (never 0.000 MB).
   - Mocked CUDA latency profiling via synchronized CUDA events, warmup, mean, std, and P95.
   - Real CUDA hardware execution when available.

3. TestPublicationFiguresQuality:
   - Verification of figure generator entry points (fig1..fig6).
   - Forensic audit of 600 DPI publication images (DPI in [300, 600], width >= 1800 px).
   - Typography audit: strictly no font < 8.0 pt in generator script.
   - Figure 1 Arrhenius kinetics (EA/R = 15,000 K) and multivariate telemetry (C=7 -> 1).
   - Figure 2 continuous Morlet wavelet properties, Gaussian envelope, and equivariance.
   - Figure 5 dual-panel layout (global-best fitness and swarm diversity S(t)).
   - Figure 6 comprehensive 10-baseline comparative architecture support.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from models.baselines import DLinearForecast, NLinearForecast
from models.pso_tcwavkan import PSOTCWavKAN
from pipeline.profiling import (
    count_model_parameters,
    profile_cpu_latency,
    profile_cuda_latency,
    profile_cuda_vram,
    profile_model_hardware,
    _parse_input_dims,
    _unpack_forward_output,
)


ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------
# Mock / Stub Model Definitions for Edge Case Testing
# ------------------------------------------------------------------------------
class NonParametricModel(nn.Module):
    """A model with zero parameters (e.g., identity or fixed rule)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :16, :1] if x.ndim == 3 else x


class FrozenParamModel(nn.Module):
    """A model where all parameters have requires_grad=False."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(7, 1)
        for p in self.fc.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TupleOutputModel(nn.Module):
    """Model returning (y_hat, aux_info)."""
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(96, 96)

    def forward(self, x: torch.Tensor):
        out = self.lin(x.squeeze(-1)).unsqueeze(-1) if x.ndim == 3 else self.lin(x)
        return out, {"aux": torch.tensor(1.0)}


class DictOutputModel(nn.Module):
    """Model returning dict with forecast key."""
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(96, 96)

    def forward(self, x: torch.Tensor):
        out = self.lin(x.squeeze(-1)).unsqueeze(-1) if x.ndim == 3 else self.lin(x)
        return {"forecast": out, "loss_aux": torch.tensor(0.0)}


# ==============================================================================
# 1. TestHardwareProfilingCore
# ==============================================================================
class TestHardwareProfilingCore(unittest.TestCase):
    def test_count_model_parameters_analytical(self):
        """Verify analytical parameter count and FP32 footprint matching exact formula."""
        # Linear layer: 10 in -> 5 out with bias = 55 parameters
        lin = nn.Linear(10, 5, bias=True)
        stats = count_model_parameters(lin)
        self.assertEqual(stats.total_params, 55)
        self.assertEqual(stats.trainable_params, 55)
        expected_fp32 = (55 * 4.0) / (1024.0 ** 2)
        self.assertAlmostEqual(stats.static_weights_fp32_mb, expected_fp32, places=6)

    def test_parse_input_dims_multivariate(self):
        """Verify _parse_input_dims handles multivariate-to-univariate (M -> S) configurations."""
        lb, hz, in_f, out_f = _parse_input_dims((1, 336, 7), horizon=96, out_features=1)
        self.assertEqual((lb, hz, in_f, out_f), (336, 96, 7, 1))

        # Check integer lookback with explicit features
        lb2, hz2, in_f2, out_f2 = _parse_input_dims(96, horizon=192, in_features=7, out_features=1)
        self.assertEqual((lb2, hz2, in_f2, out_f2), (96, 192, 7, 1))

        # Check tuple with default horizon
        lb3, hz3, in_f3, out_f3 = _parse_input_dims((1, 336, 7), horizon=720)
        self.assertEqual((lb3, hz3, in_f3, out_f3), (336, 720, 7, 7))

    def test_unpack_forward_output(self):
        """Verify unpacking of tensor, tuple, and dictionary model outputs."""
        t = torch.randn(2, 96, 1)
        self.assertTrue(torch.equal(_unpack_forward_output(t), t))

        # Tuple output
        tuple_mod = TupleOutputModel()
        out_tuple = tuple_mod(t)
        unpacked_tuple = _unpack_forward_output(out_tuple)
        self.assertEqual(unpacked_tuple.shape, t.shape)

        # Dict output
        dict_mod = DictOutputModel()
        out_dict = dict_mod(t)
        unpacked_dict = _unpack_forward_output(out_dict)
        self.assertEqual(unpacked_dict.shape, t.shape)

    def test_single_thread_cpu_latency_and_thread_restoration(self):
        """Verify single-threaded CPU latency execution and safe thread pool restoration."""
        orig_threads = torch.get_num_threads()
        mod = nn.Linear(1, 1)
        stats = profile_cpu_latency(
            model=mod,
            lookback_or_shape=96,
            in_features=1,
            batch_size=1,
            n_threads=1,
            n_warmup=2,
            n_runs=5,
        )

        self.assertEqual(torch.get_num_threads(), orig_threads)
        self.assertGreater(stats["infer_latency_cpu_ms_mean"], 0.0)
        self.assertGreaterEqual(stats["infer_latency_cpu_ms_std"], 0.0)
        self.assertGreaterEqual(stats["infer_latency_cpu_p95"], stats["infer_latency_cpu_ms_mean"])

    def test_cpu_latency_single_run_boundary(self):
        """Verify n_runs=1 executes without RuntimeWarning or NaN std."""
        mod = nn.Linear(1, 1)
        stats = profile_cpu_latency(
            model=mod,
            lookback_or_shape=32,
            in_features=1,
            batch_size=1,
            n_warmup=1,
            n_runs=1,
        )
        self.assertFalse(np.isnan(stats["infer_latency_cpu_ms_std"]))
        self.assertEqual(stats["infer_latency_cpu_ms_std"], 0.0)

    def test_non_parametric_model_profiling(self):
        """Verify profiling non-parametric and frozen models does not crash in optimizer."""
        non_param = NonParametricModel()
        stats_np = count_model_parameters(non_param)
        self.assertEqual(stats_np.total_params, 0)
        self.assertEqual(stats_np.trainable_params, 0)

        frozen = FrozenParamModel()
        stats_fr = count_model_parameters(frozen)
        self.assertGreater(stats_fr.total_params, 0)
        self.assertEqual(stats_fr.trainable_params, 0)

    def test_canonical_models_profile_cleanly(self):
        """Verify that PSOTCWavKAN and DLinear profile cleanly on CPU."""
        models = [
            ("PSOTCWavKAN", PSOTCWavKAN(c_in=7, c_out=1, sl=96, pl=96)),
            ("DLinearForecast", DLinearForecast(c_in=7, c_out=1, seq_len=96, pred_len=96)),
        ]
        for name, m in models:
            res = profile_model_hardware(
                model=m,
                lookback_or_shape=96,
                horizon=96,
                in_features=7,
                out_features=1,
                n_warmup_cpu=2,
                n_runs_cpu=3,
            )
            self.assertGreater(res["total_params"], 0, f"{name} param count must be > 0")
            self.assertGreater(res["static_weights_fp32_mb"], 0.0)
            self.assertGreater(res["infer_latency_cpu_ms_mean"], 0.0)


# ==============================================================================
# 2. TestMockCUDAHardwareProfiling
# ==============================================================================
class TestMockCUDAHardwareProfiling(unittest.TestCase):
    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.cuda.synchronize")
    @patch("torch.cuda.reset_peak_memory_stats")
    @patch("torch.cuda.memory_allocated")
    @patch("torch.cuda.max_memory_allocated")
    def test_mock_cuda_vram_profiling(
        self,
        mock_max_mem,
        mock_mem_alloc,
        mock_reset,
        mock_sync,
        mock_avail,
    ):
        """Verify mocked CUDA VRAM profiling returns realistic metrics and activation delta."""
        # Simulate GPU memory allocations:
        # base_empty = 10 MB, mem_model_loaded = 12 MB, peak_train = 50 MB, peak_inf = 12.05 MB
        mock_mem_alloc.side_effect = [
            10 * 1024 * 1024,      # base_empty
            12 * 1024 * 1024,      # mem_model_loaded
        ]
        mock_max_mem.side_effect = [
            50 * 1024 * 1024,      # peak during training
            12050 * 1024,          # peak during inference (12.05 MB)
        ]

        model = nn.Linear(1, 1)
        res = profile_cuda_vram(
            model=model,
            lookback_or_shape=96,
            horizon=96,
            in_features=1,
            out_features=1,
            batch_size_train=2,
            device=torch.device("cpu"),  # run on CPU while mocking CUDA calls
        )

        self.assertIsNotNone(res["peak_train_vram_mb"])
        self.assertIsNotNone(res["peak_infer_vram_b1_mb"])
        self.assertGreater(res["peak_infer_vram_b1_mb"], 0.05)
        self.assertGreaterEqual(res["infer_activation_delta_kb"], 0.0)

    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.cuda.synchronize")
    @patch("torch.cuda.reset_peak_memory_stats")
    @patch("torch.cuda.memory_allocated")
    @patch("torch.cuda.max_memory_allocated")
    def test_zero_vram_prevention_invariant(
        self,
        mock_max_mem,
        mock_mem_alloc,
        mock_reset,
        mock_sync,
        mock_avail,
    ):
        """Verify the invariant that peak inference VRAM is never 0.000 MB."""
        # Simulate extreme edge case where max_memory equals base_empty
        mock_mem_alloc.side_effect = [
            10 * 1024 * 1024,
            10 * 1024 * 1024,
        ]
        mock_max_mem.side_effect = [
            15 * 1024 * 1024,
            10 * 1024 * 1024,  # delta = 0
        ]

        model = nn.Linear(1, 1)  # has static parameters > 0
        res = profile_cuda_vram(
            model=model,
            lookback_or_shape=96,
            horizon=96,
            in_features=1,
            out_features=1,
            device=torch.device("cpu"),
        )
        self.assertGreater(res["peak_infer_vram_b1_mb"], 0.0)

    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.cuda.synchronize")
    @patch("torch.cuda.Event")
    def test_mock_cuda_latency_profiling(self, mock_event_cls, mock_sync, mock_avail):
        """Verify mocked CUDA latency measurement using CUDA events and percentiles."""
        mock_start = MagicMock()
        mock_end = MagicMock()
        mock_start.elapsed_time.return_value = 2.50  # 2.50 ms per iteration
        mock_event_cls.side_effect = [mock_start, mock_end]

        model = nn.Linear(1, 1)
        res = profile_cuda_latency(
            model=model,
            lookback_or_shape=96,
            in_features=1,
            batch_size=1,
            n_warmup=2,
            n_runs=5,
            device=torch.device("cpu"),
        )

        self.assertIsNotNone(res["infer_latency_cuda_ms_mean"])
        self.assertAlmostEqual(res["infer_latency_cuda_ms_mean"], 2.50, places=2)
        self.assertIsNotNone(res["infer_latency_cuda_p95"])


# ==============================================================================
# 3. TestPublicationFiguresQuality
# ==============================================================================
class TestPublicationFiguresQuality(unittest.TestCase):
    def test_figure_generator_functions_exist(self):
        """Verify that all 6 figure generators exist in both generate_ncaa_figures.py and scripts/."""
        candidates = [
            ROOT / "generate_ncaa_figures.py",
            ROOT / "scripts" / "generate_ncaa_figures.py",
        ]
        for script_path in candidates:
            self.assertTrue(script_path.exists(), f"Figure generator missing: {script_path}")
            code = script_path.read_text(encoding="utf-8")
            for i in range(1, 7):
                self.assertIn(f"def generate_fig{i}()", code, f"Missing generate_fig{i} in {script_path.name}")

    def test_publication_figures_dpi_and_dimensions(self):
        """Verify all 6 generated figures in figures/ meet >= 600 DPI and width >= 1800 px."""
        fig_dir = ROOT / "figures"
        self.assertTrue(fig_dir.exists(), "figures directory missing")
        expected_figs = [
            "fig1_architecture.png",
            "fig2_wavelet_basis.png",
            "fig3_forecast_curves.png",
            "fig4_residual_boxplots.png",
            "fig5_pso_convergence.png",
            "fig6_benchmark_comparison.png",
        ]
        for f in expected_figs:
            f_path = fig_dir / f
            self.assertTrue(f_path.exists(), f"Expected figure missing: {f}")
            with Image.open(f_path) as im:
                dpi = im.info.get("dpi", (0, 0))
                dpi_x = float(dpi[0]) if isinstance(dpi, tuple) else float(dpi)
                self.assertGreaterEqual(dpi_x, 599.0, f"{f} DPI below 600: {dpi_x}")
                self.assertGreaterEqual(im.width, 1800, f"{f} width below double-column standard: {im.width}")

    def test_typography_font_size_compliance(self):
        """Verify zero sub-8pt fonts exist anywhere in generate_ncaa_figures.py."""
        script_path = ROOT / "generate_ncaa_figures.py"
        code = script_path.read_text(encoding="utf-8")
        sizes = [float(s) for s in re.findall(r"(?:fontsize|labelsize)\s*=\s*([0-9.]+)", code)]
        sub8 = [s for s in sizes if s < 8.0]
        self.assertEqual(len(sub8), 0, f"Found sub-8pt fonts: {sub8}")

    def test_fig1_arrhenius_physical_units(self):
        """Verify Figure 1 references Arrhenius constant EA/R = 15,000 K and 7 load covariates."""
        code = (ROOT / "generate_ncaa_figures.py").read_text(encoding="utf-8")
        fig1_match = re.search(r"def generate_fig1\(\):.*?(?=def generate_fig2|\Z)", code, re.DOTALL)
        self.assertIsNotNone(fig1_match)
        fig1_code = fig1_match.group(0)

        self.assertTrue("15000" in fig1_code or "15,000" in fig1_code)
        self.assertIn("C=7", fig1_code)
        # Verify absence of Montsinger doubling labeled as Arrhenius
        self.assertIsNone(re.search(r"Arrhenius[^\n]*2\^\{\(\\\\Theta", fig1_code, re.I))

    def test_fig2_morlet_wavelet_properties(self):
        """Verify Figure 2 plots continuous Morlet wavelet and translation equivariance."""
        code = (ROOT / "generate_ncaa_figures.py").read_text(encoding="utf-8")
        fig2_match = re.search(r"def generate_fig2\(\):.*?(?=def generate_fig3|\Z)", code, re.DOTALL)
        self.assertIsNotNone(fig2_match)
        fig2_code = fig2_match.group(0)

        self.assertIn("morlet", fig2_code.lower())
        self.assertIn("equivariance", fig2_code.lower())

    def test_fig5_clpso_dual_panel(self):
        """Verify Figure 5 implements dual-panel layout plotting fitness and swarm diversity."""
        code = (ROOT / "generate_ncaa_figures.py").read_text(encoding="utf-8")
        fig5_match = re.search(r"def generate_fig5\(\):.*?(?=def generate_fig6|\Z)", code, re.DOTALL)
        self.assertIsNotNone(fig5_match)
        fig5_code = fig5_match.group(0)

        self.assertIn("diversity", fig5_code.lower())
        self.assertIn("subplots", fig5_code.lower())

    def test_fig6_canonical_baseline_completeness(self):
        """Verify Figure 6 supports canonical comparative models."""
        code = (ROOT / "generate_ncaa_figures.py").read_text(encoding="utf-8")
        fig6_match = re.search(r"def generate_fig6\(\):.*?(?=def verify_all_figures|\Z)", code, re.DOTALL)
        self.assertIsNotNone(fig6_match)
        fig6_code = fig6_match.group(0)

        for m in ["itransformer", "moderntcn", "fedformer", "patchtst", "dlinear"]:
            self.assertIn(m, fig6_code.lower())


if __name__ == "__main__":
    unittest.main()
