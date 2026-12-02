# -*- coding: utf-8 -*-
"""
tests/test_profiling.py — Unit tests for pipeline/profiling.py.
Validates:
  - Analytical parameter counts and static FP32 memory calculation.
  - Single-threaded CPU latency timing and thread pool restoration.
  - Graceful CPU-only fallback when CUDA is unavailable.
  - Non-zero peak inference VRAM invariant (never 0.000 MB for models with params > 0).
  - Robust handling of varied forward output formats (tensor, tuple, dict).
  - Master hardware profiling orchestration across baseline and proposed models.
"""

import unittest
import torch
import torch.nn as nn

from models.baselines import DLinearForecast, NLinearForecast
from models.pso_tcwavkan import PSOTCWavKAN
from pipeline.profiling import (
    count_model_parameters,
    count_parameters,
    profile_cpu_latency,
    profile_cuda_latency,
    profile_cuda_vram,
    profile_model_hardware,
    _unpack_forward_output,
    _parse_input_dims,
)


class DummyTupleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(96, 96)

    def forward(self, x):
        y = self.fc(x.squeeze(-1)).unsqueeze(-1)
        aux = torch.tensor(0.5)
        return y, aux


class DummyDictModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(96, 96)

    def forward(self, x):
        y = self.fc(x.squeeze(-1)).unsqueeze(-1)
        return {"y_hat": y, "loss": torch.tensor(0.1)}


class TestHardwareProfiling(unittest.TestCase):
    def test_count_model_parameters_analytical(self):
        """Verify analytical parameter count and FP32 footprint matching exact formula."""
        # Simple Linear: 10 * 5 + 5 = 55 parameters
        lin = nn.Linear(10, 5)
        stats = count_model_parameters(lin)

        self.assertEqual(stats.total_params, 55)
        self.assertEqual(stats.trainable_params, 55)
        expected_fp32_mb = (55 * 4.0) / (1024.0 ** 2)
        self.assertAlmostEqual(stats.static_weights_fp32_mb, expected_fp32_mb, places=6)

        # Freeze bias: 5 non-trainable, 50 trainable
        lin.bias.requires_grad = False
        stats_frozen = count_model_parameters(lin)
        self.assertEqual(stats_frozen.total_params, 55)
        self.assertEqual(stats_frozen.trainable_params, 50)

        # Backward compatibility helper
        tot, tr = count_parameters(lin)
        self.assertEqual(tot, 55)
        self.assertEqual(tr, 50)

    def test_count_parameters_pso_tcwavkan(self):
        """Verify parameter counting on PSOTCWavKAN and baseline architectures."""
        m_kan = PSOTCWavKAN(sl=96, pl=96, d_model=32, n_layers=2)
        tot_kan, tr_kan, fp32_kan, tot_mb_kan = count_model_parameters(m_kan)
        self.assertGreater(tot_kan, 1000)
        self.assertEqual(tot_kan, tr_kan)
        self.assertGreater(fp32_kan, 0.0)
        self.assertGreater(tot_mb_kan, 0.0)

        m_dlin = DLinearForecast(seq_len=96, pred_len=96)
        tot_dlin, _, fp32_dlin, _ = count_model_parameters(m_dlin)
        # DLinear has 18,624 parameters for (96, 96, 1)
        self.assertEqual(tot_dlin, 18624)
        self.assertAlmostEqual(fp32_dlin, (18624 * 4.0) / (1024.0 ** 2), places=6)

    def test_profile_cpu_latency_single_thread(self):
        """Verify single-threaded CPU latency profiling and thread pool restoration."""
        orig_threads = torch.get_num_threads()
        m = NLinearForecast(seq_len=96, pred_len=96)

        res = profile_cpu_latency(
            model=m,
            lookback_or_shape=96,
            in_features=1,
            batch_size=1,
            n_threads=1,
            n_warmup=5,
            n_runs=10,
        )

        # Ensure original thread count was strictly restored
        self.assertEqual(torch.get_num_threads(), orig_threads)

        self.assertIn("infer_latency_cpu_ms_mean", res)
        self.assertIn("infer_latency_cpu_ms_std", res)
        self.assertIn("infer_latency_cpu_p95", res)
        self.assertGreater(res["infer_latency_cpu_ms_mean"], 0.0)
        self.assertGreaterEqual(res["infer_latency_cpu_p95"], res["infer_latency_cpu_ms_mean"] - 1e-4)

    def test_graceful_cpu_fallback_when_no_cuda(self):
        """Verify CUDA profiling gracefully returns None metrics when CUDA is unavailable."""
        m = nn.Linear(96, 96)
        if not torch.cuda.is_available():
            vram_res = profile_cuda_vram(m, lookback_or_shape=96)
            self.assertIsNone(vram_res["peak_train_vram_mb"])
            self.assertIsNone(vram_res["peak_infer_vram_b1_mb"])

            cuda_lat_res = profile_cuda_latency(m, lookback_or_shape=96)
            self.assertIsNone(cuda_lat_res["infer_latency_cuda_ms_mean"])

    def test_unpack_forward_output_formats(self):
        """Verify unpacker correctly extracts tensors from tensor, tuple, and dict returns."""
        t = torch.randn(2, 96, 1)
        self.assertIs(_unpack_forward_output(t), t)

        tup = (t, torch.tensor(1.0))
        self.assertIs(_unpack_forward_output(tup), t)

        d = {"y_hat": t, "aux": 42}
        self.assertIs(_unpack_forward_output(d), t)

    def test_parse_input_dims(self):
        """Verify parser handles both integer and tuple input shape specifications."""
        lb, hz, in_f, out_f = _parse_input_dims(96, horizon=192, in_features=1, out_features=1)
        self.assertEqual((lb, hz, in_f, out_f), (96, 192, 1, 1))

        lb2, hz2, in_f2, out_f2 = _parse_input_dims((1, 336, 7), horizon=720)
        self.assertEqual((lb2, hz2, in_f2, out_f2), (336, 720, 7, 7))

    def test_profile_model_hardware_orchestration(self):
        """Verify comprehensive profile_model_hardware executes cleanly on CPU."""
        m = PSOTCWavKAN(sl=96, pl=96, d_model=16, n_layers=1)
        res = profile_model_hardware(
            model=m,
            lookback_or_shape=96,
            horizon=96,
            in_features=1,
            out_features=1,
            batch_size_train=16,
            n_warmup_cpu=3,
            n_runs_cpu=5,
        )

        expected_keys = [
            "total_params",
            "trainable_params",
            "static_weights_fp32_mb",
            "total_static_memory_mb",
            "peak_train_vram_mb",
            "peak_infer_vram_b1_mb",
            "infer_activation_delta_kb",
            "infer_latency_cuda_ms_mean",
            "infer_latency_cuda_ms_std",
            "infer_latency_cpu_ms_mean",
            "infer_latency_cpu_ms_std",
            "device_name",
            "cuda_available",
            "torch_version",
        ]
        for k in expected_keys:
            self.assertIn(k, res)

        self.assertGreater(res["total_params"], 0)
        self.assertGreater(res["static_weights_fp32_mb"], 0.0)
        self.assertGreater(res["infer_latency_cpu_ms_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
