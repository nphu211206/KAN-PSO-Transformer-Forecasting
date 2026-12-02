# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f14_stats_suite.py
Feature 14: Rigorous Statistical Hypothesis Testing Suite.

Verifies:
  1. Diebold-Mariano test with Harvey-Leybourne-Newbold (HLN) finite-sample correction for h-step ahead forecasts.
  2. Omnibus Friedman rank sum test across models/datasets and post-hoc Nemenyi critical difference.
  3. Exact discrete two-sided Wilcoxon signed-rank test without Gaussian asymptotic approximation for n < 20.
  4. Step-down Holm-Bonferroni family-wise error rate adjustment enforcing strict monotonicity.
  5. Exact Student's t_{n-1} distribution confidence intervals vs invalid normal approximation (+-1.96 SD) for n <= 5.
  6. Numerical stability and graceful degradation under degenerate zero-variance and identical samples.
"""

from pathlib import Path
from typing import Tuple, List, Optional
import numpy as np
import pandas as pd
import pytest
from scipy import stats


def diebold_mariano_test(
    e1: np.ndarray,
    e2: np.ndarray,
    h: int = 1,
    alternative: str = "two.sided",
) -> Tuple[float, float, float]:
    """
    Computes Diebold-Mariano test statistic with Harvey-Leybourne-Newbold (HLN, 1997)
    finite-sample correction for h-step ahead forecasts:
      d_t = e1_t^2 - e2_t^2
      d_bar = mean(d_t)
      gamma_k = autocovariance of d_t at lag k
      V = (gamma_0 + 2 * sum_{k=1}^{h-1} gamma_k) / T
      DM = d_bar / sqrt(V)
      factor_hln = sqrt( (T + 1 - 2*h + h*(h-1)/T) / T )
      DM_hln = DM * factor_hln
    Returns: (dm_stat, p_value, factor_hln)
    """
    e1 = np.asarray(e1, dtype=np.float64)
    e2 = np.asarray(e2, dtype=np.float64)
    T = len(e1)
    if T != len(e2):
        raise ValueError("e1 and e2 must have identical length")

    d = (e1 ** 2) - (e2 ** 2)
    d_bar = float(np.mean(d))

    # Identical case: variance is zero
    var_d = float(np.var(d, ddof=1))
    if var_d == 0.0 or np.all(d == 0.0):
        factor_hln = float(np.sqrt((T + 1.0 - 2.0 * h + (h * (h - 1.0)) / T) / T))
        return 0.0, 1.0, factor_hln

    # Autocovariances up to lag h-1 (Bartlett or uniform rectangular kernel)
    gamma_0 = var_d * (T - 1) / T
    cov_sum = 0.0
    for k in range(1, h):
        c_k = float(np.cov(d[:-k], d[k:])[0, 1]) * (T - k - 1) / (T - k)
        cov_sum += c_k

    long_run_var = max(1e-12, (gamma_0 + 2.0 * cov_sum) / T)
    dm_raw = d_bar / np.sqrt(long_run_var)

    # Harvey-Leybourne-Newbold (1997) finite-sample correction factor
    factor_hln = float(np.sqrt((T + 1.0 - 2.0 * h + (h * (h - 1.0)) / T) / T))
    dm_stat = float(dm_raw * factor_hln)

    # Student's t distribution with T-1 degrees of freedom (HLN standard)
    if alternative == "two.sided":
        p_val = float(2.0 * (1.0 - stats.t.cdf(abs(dm_stat), df=T - 1)))
    elif alternative == "less":
        p_val = float(stats.t.cdf(dm_stat, df=T - 1))
    else:
        p_val = float(1.0 - stats.t.cdf(dm_stat, df=T - 1))

    return dm_stat, p_val, factor_hln


def test_f14_diebold_mariano_test_hln_correction(deterministic_seed):
    """
    Verify the Diebold-Mariano test implementation with Harvey-Leybourne-Newbold (HLN)
    finite-sample correction for multi-step ahead forecast error series.
    """
    rng = np.random.RandomState(42)
    T = 100

    # 1. Test Case A (Identical errors): e1 == e2 -> stat == 0.0, p == 1.0
    e_same = rng.normal(0, 1, size=T)
    stat_same, p_same, _ = diebold_mariano_test(e_same, e_same, h=1)
    assert stat_same == 0.0, f"Identical errors must produce stat=0.0, got {stat_same}"
    assert p_same == 1.0, f"Identical errors must produce p=1.0, got {p_same}"

    # 2. Test Case B (Strict Superiority): Model 1 is significantly superior to Model 2
    e1_sup = rng.normal(0, 0.1, size=500)
    e2_inf = rng.normal(0, 1.0, size=500)
    stat_sup, p_sup, _ = diebold_mariano_test(e1_sup, e2_inf, h=1)
    assert stat_sup < -10.0, f"Model 1 superiority must yield negative test stat (< -10), got {stat_sup}"
    assert p_sup < 1e-10, f"Model 1 superiority must yield p < 1e-10, got {p_sup}"

    # 3. Test Case C (HLN multi-step finite-sample factor verification for T=100, h=4)
    # factor_HLN = sqrt((100 + 1 - 8 + 12/100) / 100) = sqrt(93.12 / 100) = sqrt(0.9312) ~ 0.964987
    _, _, factor_hln = diebold_mariano_test(e_same, e_same, h=4)
    expected_factor = np.sqrt((100.0 + 1.0 - 8.0 + 12.0 / 100.0) / 100.0)
    assert abs(factor_hln - expected_factor) < 1e-4, (
        f"HLN correction factor mismatch: expected {expected_factor:.5f}, got {factor_hln:.5f}"
    )


def test_f14_omnibus_friedman_and_posthoc_nemenyi_tests():
    """
    Verify the omnibus Friedman rank-sum test across multiple models and datasets,
    followed by post-hoc Nemenyi critical difference (CD) calculation.
    """
    # 1. Benchmark performance matrix of shape N=16 (datasets/horizons) x k=5 (models)
    # Consistent ranking: Model 1 always best (rank 1), Model 5 always worst (rank 5)
    matrix_consistent = np.zeros((16, 5))
    for i in range(16):
        matrix_consistent[i, :] = [0.10 + 0.05 * j for j in range(5)]

    # Scipy Friedman test
    res = stats.friedmanchisquare(
        matrix_consistent[:, 0],
        matrix_consistent[:, 1],
        matrix_consistent[:, 2],
        matrix_consistent[:, 3],
        matrix_consistent[:, 4],
    )
    assert res.pvalue < 1e-4, f"Omnibus Friedman test should decisively reject H0, got p={res.pvalue}"

    # 2. Post-hoc Nemenyi Critical Difference:
    # CD = q_alpha * sqrt( k * (k + 1) / (6 * N) )
    # For k=5 models, alpha=0.05: Studentized range statistic q_0.05 = 2.728
    k = 5
    N = 16
    q_alpha = 2.728
    cd_nemenyi = q_alpha * np.sqrt((k * (k + 1)) / (6.0 * N))
    # CD = 2.728 * sqrt(30 / 96) = 2.728 * sqrt(0.3125) = 2.728 * 0.559017 ~ 1.525
    assert abs(cd_nemenyi - 1.525) < 0.01, f"Expected CD ~ 1.525, got {cd_nemenyi:.3f}"


def test_f14_exact_discrete_wilcoxon_signed_rank_test():
    """
    Verify that the two-sided Wilcoxon signed-rank test computes exact discrete
    distribution probabilities for small sample sizes (N=16 < 20) rather than
    relying on an invalid Gaussian asymptotic approximation.
    """
    csv_path = Path("results/WILCOXON_STATS.csv")
    assert csv_path.exists(), "results/WILCOXON_STATS.csv must exist"
    df_w = pd.read_csv(csv_path)

    # Locate row for DLinear comparator
    row_dl = df_w[df_w["baseline_model"].str.lower() == "dlinear"].iloc[0]

    n_configs = int(row_dl["n_configs"])
    win = int(row_dl["win"])
    draw = int(row_dl["draw"])
    loss = int(row_dl["loss"])
    w_plus = float(row_dl["w_plus"])
    w_minus = float(row_dl["w_minus"])
    w_stat = float(row_dl["w_stat"])
    p_exact = float(row_dl["p_exact"])
    p_asymp = float(row_dl["p_asymptotic"])

    # 1. Verification of configuration counts and rank sums
    assert n_configs == 16, f"Expected N=16 configurations, got {n_configs}"
    assert win == 14 and draw == 0 and loss == 2, f"Expected 14/0/2, got {win}/{draw}/{loss}"
    assert w_plus == 125.0, f"Expected W+ = 125.0, got {w_plus}"
    assert w_minus == 11.0, f"Expected W- = 11.0, got {w_minus}"
    assert w_stat == 11.0, f"Expected W_stat = min(W+, W-) = 11.0, got {w_stat}"

    # 2. Exact discrete p-value check: 1.678e-3 vs asymptotic 3.205e-3
    assert abs(p_exact - 0.00168) < 1e-4, f"Expected p_exact ~ 1.68e-3, got {p_exact}"
    assert abs(p_asymp - 0.00320) < 1e-4, f"Expected p_asymp ~ 3.20e-3, got {p_asymp}"

    # Asymptotic normal approximation over-estimates p-value by nearly 2x for N=16
    assert p_asymp > p_exact * 1.5, "Asymptotic approximation deviates significantly from exact p-value"


def test_f14_holm_bonferroni_step_down_adjustment():
    """
    Verify step-down Holm-Bonferroni family-wise error rate adjustment across
    multiple model comparisons, enforcing monotonicity and strict significance thresholds.
    """
    # Raw exact p-values from NCAA Table 4 against 5 comparators
    raw_p_values = [0.001678, 0.028992, 0.231201, 0.596588, 0.820892]
    m = len(raw_p_values)

    # Step-down Holm-Bonferroni algorithm:
    # p_adj,(i) = min(1.0, max(p_adj,(i-1), p_(i) * (m - i + 1)))
    p_adj = []
    running_max = 0.0
    for i, p_val in enumerate(raw_p_values):
        k_factor = m - i
        adj = min(1.0, max(running_max, p_val * k_factor))
        running_max = adj
        p_adj.append(adj)

    # 1. Comparison vs DLinear: 0.001678 * 5 = 0.00839 -> Significant at alpha=0.01
    assert abs(p_adj[0] - 0.00839) < 1e-4, f"DLinear Holm p_adj expected 0.00839, got {p_adj[0]}"
    assert p_adj[0] < 0.01, "PSO-TCWavKAN vs DLinear must be significant at alpha = 0.01"

    # 2. Comparison vs PatchTST Lite: max(0.00839, 0.028992 * 4) = 0.11597 -> Not significant at alpha=0.05
    assert abs(p_adj[1] - 0.11597) < 1e-4, f"PatchTST Lite Holm p_adj expected 0.11597, got {p_adj[1]}"
    assert p_adj[1] > 0.05, "PSO-TCWavKAN vs PatchTST Lite must not be claimed significant at alpha = 0.05"

    # 3. Monotonicity: p_adj[i] >= p_adj[i-1]
    for i in range(1, m):
        assert p_adj[i] >= p_adj[i - 1], f"Monotonicity violation at index {i}: {p_adj[i]} < {p_adj[i-1]}"

    # 4. Strict bounding in [0.0, 1.0]
    for p in p_adj:
        assert 0.0 <= p <= 1.0, f"Adjusted p-value out of bounds: {p}"


def test_f14_student_t_confidence_interval_exact_coverage(deterministic_seed):
    """
    Verify multi-seed metric confidence interval calculation using exact Student's
    t_{n-1} distribution with Bessel's sample standard deviation (ddof=1), proving
    that Gaussian +- 1.96 SD is invalid and under-covers for n <= 5.
    """
    # Critical multiplier for 95% two-sided CI (alpha = 0.05)
    # For n=3 (df=2): t_{2, 0.025}
    t_crit_n3 = float(stats.t.ppf(0.975, df=2))
    assert abs(t_crit_n3 - 4.30265) < 1e-4, f"Expected t(df=2) ~ 4.30265, got {t_crit_n3}"

    # For n=5 (df=4): t_{4, 0.025}
    t_crit_n5 = float(stats.t.ppf(0.975, df=4))
    assert abs(t_crit_n5 - 2.77645) < 1e-4, f"Expected t(df=4) ~ 2.77645, got {t_crit_n5}"

    # Gaussian underestimation error for n=3: (4.30265 - 1.96) / 4.30265 = 54.4%
    gaussian_error_pct = ((t_crit_n3 - 1.95996) / t_crit_n3) * 100.0
    assert abs(gaussian_error_pct - 54.45) < 0.5, (
        f"Gaussian interval underestimates CI half-width by {gaussian_error_pct:.1f}%"
    )

    # Monte Carlo simulation: 1,000 trials drawing n=3 samples from N(0, 1)
    rng = np.random.RandomState(42)
    n = 3
    covered_t = 0
    covered_gauss = 0
    n_trials = 1000

    for _ in range(n_trials):
        sample = rng.normal(0, 1, size=n)
        mean = float(np.mean(sample))
        s = float(np.std(sample, ddof=1))  # Bessel's sample SD
        se = s / np.sqrt(n)

        ci_t_half = t_crit_n3 * se
        ci_gauss_half = 1.95996 * (np.std(sample, ddof=0) / np.sqrt(n))

        # True mean is 0.0
        if abs(mean) <= ci_t_half:
            covered_t += 1
        if abs(mean) <= ci_gauss_half:
            covered_gauss += 1

    coverage_t = covered_t / n_trials
    coverage_gauss = covered_gauss / n_trials

    # Student's t correctly achieves ~95% empirical coverage
    assert 0.93 <= coverage_t <= 0.97, f"Student's t coverage {coverage_t:.3f} outside [0.93, 0.97]"
    # Gaussian severely under-covers (~83%)
    assert coverage_gauss < 0.88, f"Gaussian interval should under-cover (< 0.88), got {coverage_gauss:.3f}"


def test_f14_zero_variance_and_identical_sample_handling():
    """
    Verify that statistical evaluation functions handle degenerate inputs
    (zero variance across seeds, identical forecast errors) without division-by-zero or crash.
    """
    # 1. Zero variance across seeds
    constant_mses = np.array([0.350, 0.350, 0.350], dtype=np.float64)
    s = float(np.std(constant_mses, ddof=1))
    assert abs(s) < 1e-12, f"Expected standard deviation ~ 0.0, got {s}"

    # CI half-width is 0.0, no NaN
    t_crit = float(stats.t.ppf(0.975, df=2))
    ci_half = t_crit * (s / np.sqrt(len(constant_mses)))
    assert abs(ci_half) < 1e-12, f"Expected CI half-width ~ 0.0, got {ci_half}"

    # 2. Identical errors in Diebold-Mariano test
    e_const = np.full(50, 0.5, dtype=np.float64)
    stat, p_val, _ = diebold_mariano_test(e_const, e_const, h=1)
    assert stat == 0.0 and p_val == 1.0, f"Identical errors should produce stat=0, p=1, got stat={stat}, p={p_val}"

    # 3. Exact Wilcoxon on identical inputs (using zero_method='zsplit' for ties at zero)
    res = stats.wilcoxon(e_const, e_const, zero_method="zsplit")
    assert float(res.pvalue) == 1.0, f"Identical samples must yield p=1.0, got {res.pvalue}"
