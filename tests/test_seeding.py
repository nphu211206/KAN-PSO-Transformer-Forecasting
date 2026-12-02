# -*- coding: utf-8 -*-
"""
tests/test_seeding.py — Unit tests for pipeline/seeding.py.
Validates:
  - Standardized benchmark seed configurations (5 seeds, 3 seeds, 2 seeds).
  - Multi-framework seeding determinism (random, numpy, torch CPU/GPU).
  - Exact Student's t critical values across degrees of freedom (df = n - 1).
  - Rejection of normal-approximation (+/- 1.96 SD) for small n.
  - Bessel sample variance correction (ddof=1).
  - Edge case handling (n=0, n=1, zero variance).
"""

import math
import random
import unittest
import numpy as np
import scipy.stats as st
import torch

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


class TestSeedingAndStudentsT(unittest.TestCase):
    def test_standard_seed_constants(self):
        """Verify standard seed definitions match NCAA Q1 requirements."""
        self.assertEqual(STANDARD_SEEDS, [2024, 2025, 2026, 2027, 2028])
        self.assertEqual(len(STANDARD_SEEDS), 5)
        self.assertEqual(BENCHMARK_SEEDS_3, [2024, 2025, 2026])
        self.assertEqual(SMOKE_SEEDS_2, [2024, 2025])
        self.assertIs(STUDENT_T_95_CRITICAL, STUDENTS_T_CRITICAL_VALUES)

    def test_deterministic_seeding(self):
        """Verify set_seed produces reproducible states across random, numpy, and torch."""
        seed = 2024

        # Run 1
        set_seed(seed, deterministic=True)
        py_val1 = [random.random() for _ in range(5)]
        np_val1 = np.random.randn(5).tolist()
        th_val1 = torch.randn(5).tolist()

        # Run 2 with same seed
        set_seed(seed, deterministic=True)
        py_val2 = [random.random() for _ in range(5)]
        np_val2 = np.random.randn(5).tolist()
        th_val2 = torch.randn(5).tolist()

        self.assertEqual(py_val1, py_val2)
        self.assertEqual(np_val1, np_val2)
        self.assertEqual(th_val1, th_val2)

        # Run 3 with different seed should produce different values
        set_seed(2025, deterministic=True)
        np_val3 = np.random.randn(5).tolist()
        self.assertNotEqual(np_val1, np_val3)

    def test_seed_worker_execution(self):
        """Verify DataLoader worker init function executes deterministically without error."""
        set_seed(2024)
        seed_worker(0)
        v1 = np.random.randn(3).tolist()
        set_seed(2024)
        seed_worker(0)
        v2 = np.random.randn(3).tolist()
        self.assertEqual(v1, v2)

    def test_students_t_critical_values_table(self):
        """Verify precomputed critical values match exact scipy Student's t quantiles."""
        for df, t_val in STUDENTS_T_CRITICAL_VALUES.items():
            exact_t = float(st.t.ppf(0.975, df=df))
            self.assertAlmostEqual(t_val, exact_t, delta=0.005,
                                  msg=f"Mismatch for df={df}: table={t_val}, exact={exact_t}")

        # Specifically verify n=3 (df=2) and n=5 (df=4)
        t_2 = get_student_t_critical_value(df=2, confidence=0.95)
        self.assertAlmostEqual(t_2, 4.303, delta=0.001)

        t_4 = get_student_t_critical_value(df=4, confidence=0.95)
        self.assertAlmostEqual(t_4, 2.776, delta=0.001)

        # Confirm critical values for small n are strictly larger than Gaussian z=1.960
        self.assertGreater(t_2, 1.96 * 2.0)  # t_2 (4.303) is more than 2x larger than 1.96
        self.assertGreater(t_4, 1.96 * 1.4)  # t_4 (2.776) is > 40% larger than 1.96

    def test_compute_confidence_interval_n3(self):
        """Verify CI calculation on n=3 sample matches Student's t (df=2, t=4.303)."""
        data = [0.10339, 0.09862, 0.10331]
        res = compute_confidence_interval(data, confidence=0.95)

        self.assertEqual(res["n"], 3)
        self.assertEqual(res["df"], 2)
        expected_mean = float(np.mean(data))
        expected_std = float(np.std(data, ddof=1))
        expected_se = expected_std / math.sqrt(3)
        expected_me = res["t_crit"] * expected_se

        self.assertAlmostEqual(res["mean"], expected_mean, places=6)
        self.assertAlmostEqual(res["std"], expected_std, places=6)
        self.assertAlmostEqual(res["se"], expected_se, places=6)
        self.assertAlmostEqual(res["me"], expected_me, places=6)
        self.assertAlmostEqual(res["ci_low"], expected_mean - expected_me, places=6)
        self.assertAlmostEqual(res["ci_high"], expected_mean + expected_me, places=6)

        # Confirm alias works identically
        res_alias = compute_sample_stats_with_ci(data, confidence=0.95)
        self.assertEqual(res["ci_low"], res_alias["ci_low"])

    def test_compute_confidence_interval_n5(self):
        """Verify CI calculation on n=5 canonical seeds."""
        data = [0.312, 0.318, 0.315, 0.311, 0.314]
        res = compute_confidence_interval(data, confidence=0.95)

        self.assertEqual(res["n"], 5)
        self.assertEqual(res["df"], 4)
        self.assertAlmostEqual(res["t_crit"], 2.776, delta=0.001)
        self.assertTrue(res["ci_low"] < res["mean"] < res["ci_high"])

    def test_confidence_interval_edge_cases(self):
        """Verify robust handling of empty, single-element, and zero-variance data."""
        # Empty input
        res_empty = compute_confidence_interval([])
        self.assertEqual(res_empty["n"], 0)
        self.assertTrue(math.isnan(res_empty["mean"]))

        # Single element (n=1)
        res_one = compute_confidence_interval([42.0])
        self.assertEqual(res_one["n"], 1)
        self.assertEqual(res_one["mean"], 42.0)
        self.assertEqual(res_one["ci_low"], 42.0)
        self.assertEqual(res_one["ci_high"], 42.0)
        self.assertTrue(math.isnan(res_one["std"]))

        # Zero variance (constant values)
        res_const = compute_confidence_interval([5.0, 5.0, 5.0, 5.0])
        self.assertEqual(res_const["n"], 4)
        self.assertEqual(res_const["mean"], 5.0)
        self.assertEqual(res_const["std"], 0.0)
        self.assertEqual(res_const["me"], 0.0)
        self.assertEqual(res_const["ci_low"], 5.0)
        self.assertEqual(res_const["ci_high"], 5.0)


if __name__ == "__main__":
    unittest.main()
