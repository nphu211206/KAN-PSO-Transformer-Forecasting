# -*- coding: utf-8 -*-
"""
tests/test_stats_suite.py — Unit and property tests for the statistical evaluation suite.

Verifies:
1. Diebold-Mariano test with HLN finite-sample correction and Bartlett kernel fallback.
2. Omnibus Friedman test and Iman-Davenport F-statistic with tie corrections.
3. Post-Hoc Nemenyi Critical Distance (CD) matching Demšar (2006) theoretical values.
4. Exact Discrete Wilcoxon Signed-Rank Test rejecting normal approximation for n < 20.
5. Step-Down Holm-Bonferroni correction and monotonicity enforcement.
6. Exact Student's t_(n-1) confidence intervals replacing invalid +/- 1.96 * SD.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.stats as stats

from pipeline.stats_suite import (
    FriedmanResult,
    compute_exact_student_t_ci,
    diebold_mariano_test,
    exact_wilcoxon_signed_rank_test,
    friedman_test,
    holm_wilcoxon_test,
    nemenyi_cd,
    nemenyi_critical_distance,
)


class TestDieboldMariano:
    """Tests for Diebold-Mariano paired forecast comparison."""

    def test_diebold_mariano_synthetic_vector_accuracy(self):
        """Verify DM test statistic and p-value against known synthetic benchmark."""
        np.random.seed(42)
        T = 100
        e1 = np.random.randn(T)
        e2 = np.random.randn(T) + 0.2
        dm, p = diebold_mariano_test(e1, e2, h=4, criterion="mse", alternative="two.sided")

        # Analytical reference: dm approx -0.8033
        assert abs(dm - -0.8033) < 1e-3
        assert 0.0 <= p <= 1.0

    def test_diebold_mariano_horizon_1_simplification(self):
        """At h=1, autocovariance sum is zero, and HLN factor is sqrt((T-1)/T)."""
        np.random.seed(123)
        T = 50
        e1 = np.random.randn(T)
        e2 = np.random.randn(T) + 0.5
        dm, p = diebold_mariano_test(e1, e2, h=1, criterion="mse")

        d = e1 ** 2 - e2 ** 2
        d_bar = np.mean(d)
        gamma0 = np.mean((d - d_bar) ** 2)
        hln = np.sqrt((T - 1.0) / T)
        expected_dm = hln * (d_bar / np.sqrt(gamma0 / T))
        assert abs(dm - expected_dm) < 1e-5

    def test_diebold_mariano_identical_series_zero_division(self):
        """Identical errors (d_t = 0) must return DM=0.0, p=1.0 without zero-division warning."""
        e1 = [0.5, -0.2, 0.8, -0.4, 0.1]
        e2 = [0.5, -0.2, 0.8, -0.4, 0.1]
        dm, p = diebold_mariano_test(e1, e2, h=2)
        assert dm == 0.0
        assert p == 1.0

    def test_diebold_mariano_negative_autocovariance_bartlett_fallback(self):
        """Strong negative lag-1 autocovariance causing V <= 0 triggers Bartlett Newey-West fallback."""
        # Alternating sequence creates strong negative autocorrelation at lag 1
        d_diff = np.array([1.0, -1.0] * 50)
        e1 = np.sqrt(np.maximum(0.0, d_diff + 2.0))
        e2 = np.sqrt(np.maximum(0.0, 2.0 - d_diff))
        # At h=2, rectangular V = gamma0 + 2*gamma1 < 0
        dm, p = diebold_mariano_test(e1, e2, h=2)
        assert not np.isnan(dm)
        assert not np.isnan(p)

    def test_diebold_mariano_mae_and_callable_criteria(self):
        """Verify MAE loss and user-defined callable loss function."""
        e1 = np.array([1.0, 2.5, 1.5, 3.0, 2.0, 4.0, 3.5, 2.0, 1.8, 3.2])
        e2 = np.array([2.0, 3.5, 2.2, 4.2, 3.1, 4.8, 4.0, 3.2, 2.9, 4.1])

        dm_mae, p_mae = diebold_mariano_test(e1, e2, h=1, criterion="mae")
        assert dm_mae < 0.0  # e1 has smaller absolute error

        # Custom Huber-like criterion
        huber = lambda e: np.where(np.abs(e) < 1.0, 0.5 * e**2, np.abs(e) - 0.5)
        dm_custom, p_custom = diebold_mariano_test(e1, e2, h=1, criterion=huber)
        assert dm_custom < 0.0


class TestOmnibusFriedman:
    """Tests for Omnibus Friedman test and Iman-Davenport F-statistic."""

    def test_friedman_known_matrix_accuracy(self):
        """Verify chi2_F, F_F, and p-values on known textbook matrix."""
        # N = 4 datasets, k = 3 algorithms
        data = np.array([
            [0.10, 0.20, 0.30],
            [0.15, 0.12, 0.25],
            [0.08, 0.09, 0.12],
            [0.22, 0.25, 0.28],
        ])
        res = friedman_test(data)

        # Expected chi2 = 6.5, F_F = 13.0, p_F approx 0.00659
        assert abs(res["chi2_F"] - 6.5) < 1e-5
        assert abs(res["F_F"] - 13.0) < 1e-5
        assert abs(res["p_F"] - 0.00659) < 1e-4
        assert res["df1"] == 2
        assert res["df2"] == 6

    def test_friedman_tuple_unpacking_interface(self):
        """Verify FriedmanResult supports tuple unpacking (f_stat, p_val = friedman_test(...))."""
        data = np.array([
            [0.1, 0.2, 0.3],
            [0.2, 0.3, 0.4],
            [0.3, 0.4, 0.5],
        ])
        f_stat, p_val = friedman_test(data)
        assert isinstance(f_stat, float)
        assert isinstance(p_val, float)

    def test_friedman_tie_correction(self):
        """Verify tie correction factor adjustment when algorithms tie in ranks."""
        data_ties = np.array([
            [0.1, 0.1, 0.3],  # Tied rank: 1.5, 1.5, 3
            [0.2, 0.3, 0.3],  # Tied rank: 1, 2.5, 2.5
            [0.1, 0.2, 0.3],
        ])
        res = friedman_test(data_ties)
        assert res["chi2_F"] > 0.0
        assert 0.0 <= res["p_F"] <= 1.0

    def test_friedman_perfect_rank_separation(self):
        """When rank separation is absolute, denominator is 0 -> F_F is inf, p_F is 0.0."""
        # Model 0 always rank 1, Model 1 always rank 2, Model 2 always rank 3
        data_perf = np.array([
            [0.1, 0.2, 0.3],
            [0.1, 0.2, 0.3],
            [0.1, 0.2, 0.3],
            [0.1, 0.2, 0.3],
        ])
        res = friedman_test(data_perf)
        assert np.isinf(res["F_F"])
        assert res["p_F"] == 0.0


class TestNemenyiCriticalDistance:
    """Tests for Nemenyi Critical Distance calculations."""

    def test_nemenyi_critical_values_match_demsar_2006(self):
        """Verify q_alpha values against Demšar (2006 JMLR Table 5)."""
        # Demšar Table 5 values at alpha = 0.05:
        # k=2: 1.960, k=3: 2.344, k=4: 2.569, k=5: 2.728, k=10: 3.164
        q_vals = {
            2: 1.9600,
            3: 2.3437,
            4: 2.5690,
            5: 2.7278,
            10: 3.1637,
        }
        for k, expected_q in q_vals.items():
            # Analytical q_alpha = studentized_range.ppf(0.95, k, inf) / sqrt(2)
            computed_q = float(stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2.0))
            assert abs(computed_q - expected_q) < 1e-3

    def test_nemenyi_cd_formula(self):
        """Verify Nemenyi CD calculation CD = q_alpha * sqrt(k*(k+1)/(6*N))."""
        k, N = 5, 10
        q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2.0)
        expected_cd = q * np.sqrt((k * (k + 1.0)) / (6.0 * N))
        assert abs(nemenyi_critical_distance(k, N, alpha=0.05) - expected_cd) < 1e-6
        assert abs(nemenyi_cd(k, N, alpha=0.05) - expected_cd) < 1e-6


class TestExactDiscreteWilcoxon:
    """Tests for Exact Discrete Wilcoxon signed-rank test and normal approximation rejection."""

    def test_wilcoxon_rejection_of_normal_approx_for_n5(self):
        """
        Prove that for n=5 seeds where one model wins all 5 seeds (W=0),
        the exact discrete two-sided p-value is 2 / 2^5 = 0.0625 > 0.05.
        The exact test correctly REFUSES to falsely claim p < 0.05!
        """
        x1 = [0.10, 0.12, 0.11, 0.09, 0.13]  # Model 1
        x2 = [0.15, 0.16, 0.14, 0.17, 0.18]  # Model 2 (worse on all 5 seeds)

        res = exact_wilcoxon_signed_rank_test(x1, x2, alternative="two-sided")
        assert res["w_stat"] == 0.0
        assert res["n_nonzero"] == 5
        # Exact two-sided permutation p-value is 2 * (1/32) = 0.0625
        assert abs(res["p_exact"] - 0.0625) < 1e-6

        # One-sided 'less' (H1: x1 < x2) should be 1 / 32 = 0.03125
        res_less = exact_wilcoxon_signed_rank_test(x1, x2, alternative="less")
        assert abs(res_less["p_exact"] - 0.03125) < 1e-6

    def test_wilcoxon_half_integer_tied_ranks(self):
        """Verify handling of tied absolute differences producing half-integer ranks."""
        # Absolute differences: |d| = [0.05, 0.05, 0.10, 0.15]
        # Ranks: [1.5, 1.5, 3, 4]
        diffs = [0.05, -0.05, 0.10, 0.15]
        res = exact_wilcoxon_signed_rank_test(diffs, alternative="two-sided")
        assert 0.0 <= res["p_exact"] <= 1.0
        assert res["w_minus"] == 1.5
        assert res["w_plus"] == 1.5 + 3.0 + 4.0  # 8.5
        assert res["w_stat"] == 1.5

    def test_wilcoxon_all_zero_differences(self):
        """Verify graceful return when all paired differences are zero."""
        x1 = [1.0, 2.0, 3.0]
        x2 = [1.0, 2.0, 3.0]
        res = exact_wilcoxon_signed_rank_test(x1, x2)
        assert res["w_stat"] == 0.0
        assert res["p_exact"] == 1.0
        assert res["n_nonzero"] == 0


class TestHolmBonferroniAndStudentT:
    """Tests for Step-Down Holm correction and exact Student's t confidence intervals."""

    def test_holm_bonferroni_monotonicity_and_fwer(self):
        """Verify Step-Down Holm-Bonferroni maintains strict monotonicity in adjusted p-values."""
        errors_dict = {
            "pso_tcwavkan": [0.05, 0.06, 0.04, 0.05, 0.06, 0.04, 0.05, 0.06, 0.05, 0.04] * 2,
            "itransformer": [0.08, 0.09, 0.07, 0.08, 0.09, 0.07, 0.08, 0.09, 0.08, 0.07] * 2,
            "patchtst":     [0.07, 0.08, 0.06, 0.07, 0.08, 0.06, 0.07, 0.08, 0.07, 0.06] * 2,
            "dlinear":      [0.10, 0.11, 0.09, 0.10, 0.11, 0.09, 0.10, 0.11, 0.10, 0.09] * 2,
        }

        df_res = holm_wilcoxon_test(errors_dict, baseline="pso_tcwavkan", alpha=0.05)
        assert len(df_res) == 3
        assert list(df_res.columns) == ["model", "w_stat", "w_plus", "w_minus", "p_raw", "p_holm", "significant"]

        # Verify monotonicity when sorted by p_raw
        df_sorted = df_res.sort_values(by="p_raw")
        p_holm_vals = df_sorted["p_holm"].tolist()
        for i in range(len(p_holm_vals) - 1):
            assert p_holm_vals[i] <= p_holm_vals[i + 1]

    def test_exact_student_t_ci_accuracy(self):
        """Verify exact Student's t critical values for n=3 (df=2) and n=5 (df=4)."""
        data_n5 = [0.082, 0.085, 0.081, 0.084, 0.083]
        ci_n5 = compute_exact_student_t_ci(data_n5, alpha=0.05)

        # t_{0.025, 4} = 2.7764
        assert abs(ci_n5["t_crit"] - 2.7764) < 1e-4
        assert ci_n5["df"] == 4
        assert abs(ci_n5["mean"] - np.mean(data_n5)) < 1e-6
        assert abs(ci_n5["std"] - np.std(data_n5, ddof=1)) < 1e-6
        assert abs(ci_n5["ci_upper"] - (ci_n5["mean"] + ci_n5["margin"])) < 1e-6
        assert abs(ci_n5["ci_lower"] - (ci_n5["mean"] - ci_n5["margin"])) < 1e-6

        # n=3 seeds
        data_n3 = [0.10, 0.12, 0.11]
        ci_n3 = compute_exact_student_t_ci(data_n3, alpha=0.05)
        # t_{0.025, 2} = 4.3027
        assert abs(ci_n3["t_crit"] - 4.3027) < 1e-4
        assert ci_n3["df"] == 2

    def test_student_t_ci_edge_cases(self):
        """Verify error on n < 2 and proper handling of zero-variance series."""
        with pytest.raises(ValueError, match="at least n >= 2"):
            compute_exact_student_t_ci([0.5])

        # Zero variance: margin = 0.0, ci_lower = ci_upper = mean
        ci_zero = compute_exact_student_t_ci([0.2, 0.2, 0.2])
        assert ci_zero["std"] == 0.0
        assert ci_zero["margin"] == 0.0
        assert abs(ci_zero["ci_lower"] - 0.2) < 1e-6
        assert abs(ci_zero["ci_upper"] - 0.2) < 1e-6
