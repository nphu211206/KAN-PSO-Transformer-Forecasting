# -*- coding: utf-8 -*-
"""
pipeline/stats_suite.py — Statistical Evaluation and Hypothesis Testing Suite.

Implements rigorous, publication-grade statistical testing procedures for time-series
forecasting benchmarks (targeting Springer Nature NCAA Q1 standard):

1. Diebold-Mariano Test (Diebold & Mariano 1995; Harvey, Leybourne & Newbold 1997)
   - Pairwise forecast loss differential test with multi-step MA(h-1) autocorrelation truncation.
   - Harvey-Leybourne-Newbold (HLN) small-sample modification factor.
   - Guaranteed positive semi-definite variance via Newey-West Bartlett kernel fallback.
   - Evaluated against Student's t(T-1) reference distribution.

2. Omnibus Friedman Test & Iman-Davenport F-Statistic (Friedman 1937, 1940; Iman & Davenport 1980)
   - Non-parametric multiple-model benchmark ranking across evaluation datasets/horizons.
   - Average model rankings, tie-corrected Chi-Square statistic, and Iman-Davenport F-ratio.

3. Post-Hoc Nemenyi Critical Distance (Nemenyi 1963; Demšar 2006 JMLR)
   - Exact analytical critical difference (CD) calculation via Studentized range distribution.

4. Exact Discrete Wilcoxon Signed-Rank Test (Wilcoxon 1945; Pratt 1959)
   - Exact combinatorial permutation distribution via Dynamic Programming generating functions.
   - Strictly rejects asymptotic Gaussian normal approximation for small samples (n < 20).
   - Resolves half-integer tied ranks via exact integer polynomial expansion.

5. Step-Down Holm-Bonferroni Family-Wise Error Rate Control (Holm 1979)
   - Enforces monotonicity in adjusted p-values and applies strict p_adj <= 0.05 rejection rule.

6. Exact Student's t_(n-1) Confidence Intervals (Student 1908)
   - Exact confidence intervals for multi-seed experimental runs (n=3, n=5),
     strictly replacing invalid Gaussian +/- 1.96 * SD and +/- 1.96 * SE.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scipy.stats as stats


class FriedmanResult(dict):
    """
    Result container for Omnibus Friedman and Iman-Davenport tests.
    Supports both dictionary key access (res['F_F']) and tuple unpacking (f_stat, p_val = res).
    """

    def __iter__(self):
        # Enables tuple unpacking: f_stat, p_val = friedman_test(...)
        return iter([self["F_F"], self["p_F"]])


def diebold_mariano_test(
    e1: Sequence[float],
    e2: Sequence[float],
    h: int = 1,
    criterion: Union[str, Callable[[np.ndarray], np.ndarray]] = "mse",
    alternative: str = "two.sided",
) -> Tuple[float, float]:
    """
    Computes the Diebold-Mariano test with Harvey, Leybourne & Newbold (1997)
    finite-sample modification and multi-step autocorrelation truncation.

    Parameters
    ----------
    e1 : Sequence[float]
        Forecast error series from Model 1 (e1 = y_true - y_pred1).
    e2 : Sequence[float]
        Forecast error series from Model 2 (e2 = y_true - y_pred2).
    h : int, optional
        Forecast horizon in steps (default 1). Autocovariances up to lag h-1 are retained.
    criterion : str or callable, optional
        Loss function to apply: 'mse' (quadratic e^2), 'mae' (absolute |e|), or custom callable.
    alternative : str, optional
        Alternative hypothesis: 'two.sided' / 'two-sided', 'less' (Model 1 better), or 'greater'.

    Returns
    -------
    Tuple[float, float]
        (dm_stat, p_value) evaluated against Student's t-distribution with df = T - 1.
    """
    e1_arr = np.asarray(e1, dtype=np.float64)
    e2_arr = np.asarray(e2, dtype=np.float64)

    if len(e1_arr) != len(e2_arr):
        raise ValueError(f"Error series length mismatch: {len(e1_arr)} vs {len(e2_arr)}")

    T = len(e1_arr)
    if T < 2:
        raise ValueError(f"Diebold-Mariano test requires at least T >= 2 observations, got T = {T}")
    if h < 1:
        raise ValueError(f"Forecast horizon h must be >= 1, got h = {h}")

    # Compute loss differential series
    if callable(criterion):
        d = criterion(e1_arr) - criterion(e2_arr)
    elif criterion.lower() == "mse":
        d = e1_arr ** 2 - e2_arr ** 2
    elif criterion.lower() == "mae":
        d = np.abs(e1_arr) - np.abs(e2_arr)
    else:
        raise ValueError(f"Unknown criterion '{criterion}'. Expected 'mse', 'mae', or callable.")

    d_bar = float(np.mean(d))

    # Identical error series or zero variance edge case
    if np.allclose(d, 0.0) or np.allclose(d, d[0]):
        return 0.0, 1.0

    d_centered = d - d_bar

    # Sample autocovariances: gamma_0, gamma_1, ..., gamma_{h-1}
    gamma = np.zeros(h, dtype=np.float64)
    gamma[0] = float(np.mean(d_centered ** 2))
    for k in range(1, h):
        gamma[k] = float(np.sum(d_centered[k:] * d_centered[:-k]) / T)

    # Rectangular window long-run variance estimate
    V = float(gamma[0] + 2.0 * np.sum(gamma[1:]))

    # Safeguard: if rectangular V <= 0 due to negative autocovariances, fallback to Newey-West
    if V <= 0.0:
        weights = 1.0 - np.arange(1, h) / float(h)
        V = float(gamma[0] + 2.0 * np.sum(weights * gamma[1:]))
        if V <= 0.0:
            V = 1e-12

    # Harvey, Leybourne & Newbold (1997) finite-sample scaling factor
    hln_factor = np.sqrt(max(1e-12, (T + 1.0 - 2.0 * h + (h * (h - 1.0)) / T) / T))
    dm_stat = float(hln_factor * (d_bar / np.sqrt(V / T)))

    # Compute p-value from Student's t(T-1) distribution
    df = T - 1
    alt_clean = alternative.lower().replace("-", ".")
    if alt_clean == "two.sided":
        p_val = float(2.0 * (1.0 - stats.t.cdf(abs(dm_stat), df=df)))
    elif alt_clean == "less":
        p_val = float(stats.t.cdf(dm_stat, df=df))
    elif alt_clean == "greater":
        p_val = float(1.0 - stats.t.cdf(dm_stat, df=df))
    else:
        raise ValueError(f"Unknown alternative hypothesis '{alternative}'. Expected 'two.sided', 'less', or 'greater'.")

    return dm_stat, p_val


def friedman_test(
    matrix_models_by_datasets: Union[np.ndarray, pd.DataFrame, Sequence[Sequence[float]]],
) -> FriedmanResult:
    """
    Computes the Omnibus Friedman Test (Friedman 1937, 1940) and Iman-Davenport (1980) F-statistic.

    Parameters
    ----------
    matrix_models_by_datasets : array-like of shape (N, k)
        Matrix of performance metrics (errors) across N benchmark datasets/configurations
        and k competing algorithms. Lower values indicate superior performance.

    Returns
    -------
    FriedmanResult
        Dictionary containing:
        - 'chi2_F': tie-corrected Friedman Chi-Square statistic
        - 'p_chi2': asymptotic Chi-Square p-value
        - 'F_F': Iman-Davenport F-statistic
        - 'p_F': Snedecor F-distribution p-value
        - 'df1', 'df2': degrees of freedom for F-test
        - 'avg_ranks': average ranks across models (1D array of length k)
    """
    mat = np.asarray(matrix_models_by_datasets, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix of shape (N, k), got {mat.ndim}D")

    N, k = mat.shape
    if N < 2:
        raise ValueError(f"Friedman test requires at least N >= 2 datasets/rows, got N = {N}")
    if k < 3:
        raise ValueError(f"Friedman test requires at least k >= 3 models/columns, got k = {k}")

    # Rank each row (1 = lowest error / best performance)
    ranks = np.zeros((N, k), dtype=np.float64)
    tie_sum = 0.0

    for i in range(N):
        row = mat[i]
        r = stats.rankdata(row)
        ranks[i] = r

        # Accumulate tie count sum: sum (t^3 - t)
        _, counts = np.unique(r, return_counts=True)
        tie_sum += float(np.sum(counts ** 3 - counts))

    avg_ranks = np.mean(ranks, axis=0)

    # Standard Friedman Chi-Square statistic
    sum_r_sq = float(np.sum(avg_ranks ** 2))
    chi2_val = (12.0 * N / (k * (k + 1.0))) * (sum_r_sq - (k * (k + 1.0) ** 2) / 4.0)

    # Tie correction factor c
    denom_tie = N * k * (k ** 2 - 1.0)
    c = 1.0 - (tie_sum / denom_tie) if denom_tie > 0 else 1.0

    if c <= 1e-12:
        chi2_adj = 0.0
        F_F = 0.0
        p_F = 1.0
        p_chi2 = 1.0
    else:
        chi2_adj = chi2_val / c
        p_chi2 = float(1.0 - stats.chi2.cdf(chi2_adj, df=k - 1))

        # Iman-Davenport F-statistic
        denom_F = N * (k - 1.0) - chi2_adj
        if denom_F <= 1e-12:
            # Perfect rank separation across all datasets
            F_F = float("inf")
            p_F = 0.0
        else:
            F_F = float(((N - 1.0) * chi2_adj) / denom_F)
            df1 = k - 1
            df2 = (k - 1) * (N - 1)
            p_F = float(1.0 - stats.f.cdf(F_F, dfn=df1, dfd=df2))

    df1 = k - 1
    df2 = (k - 1) * (N - 1)

    return FriedmanResult({
        "chi2_F": float(chi2_adj),
        "p_chi2": float(p_chi2),
        "F_F": float(F_F),
        "p_F": float(p_F),
        "df1": int(df1),
        "df2": int(df2),
        "avg_ranks": avg_ranks,
    })


def nemenyi_critical_distance(
    n_models: int,
    n_datasets: int,
    alpha: float = 0.05,
) -> float:
    """
    Computes the Post-Hoc Nemenyi Critical Distance (CD) for multiple comparisons
    following a significant omnibus Friedman test (Demšar 2006 JMLR).

    CD = q_alpha * sqrt( (k * (k + 1)) / (6 * N) )

    Parameters
    ----------
    n_models : int
        Number of competing algorithms (k >= 2).
    n_datasets : int
        Number of evaluation datasets / benchmark configurations (N >= 1).
    alpha : float, optional
        Significance level (default 0.05).

    Returns
    -------
    float
        The critical distance threshold.
    """
    k = int(n_models)
    N = int(n_datasets)

    if k < 2:
        raise ValueError(f"Nemenyi CD requires at least k >= 2 models, got k = {k}")
    if N < 1:
        raise ValueError(f"Nemenyi CD requires at least N >= 1 datasets, got N = {N}")

    # Evaluate exact Studentized range quantile divided by sqrt(2)
    q_alpha = float(stats.studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0))
    cd = float(q_alpha * np.sqrt((k * (k + 1.0)) / (6.0 * N)))
    return cd


# Alias for concise function invocation
nemenyi_cd = nemenyi_critical_distance


def exact_wilcoxon_signed_rank_test(
    x1: Sequence[float],
    x2: Optional[Sequence[float]] = None,
    alternative: str = "two-sided",
) -> Dict[str, Union[float, int]]:
    """
    Computes the exact discrete Wilcoxon Signed-Rank Test using Dynamic Programming
    generating functions. Strictly rejects asymptotic normal approximation for n < 20.

    Handles tied absolute ranks via integer polynomial expansion (scaling by 2).

    Parameters
    ----------
    x1 : Sequence[float]
        First paired series, or paired differences if x2 is None.
    x2 : Sequence[float], optional
        Second paired series.
    alternative : str, optional
        'two-sided', 'less' (x1 < x2), or 'greater' (x1 > x2).

    Returns
    -------
    Dict[str, Union[float, int]]
        - 'w_stat': min(W+, W-) for two-sided, or directional rank sum
        - 'w_plus': sum of positive ranks
        - 'w_minus': sum of negative ranks
        - 'p_exact': exact discrete permutation p-value
        - 'n_nonzero': count of non-zero paired differences
    """
    arr1 = np.asarray(x1, dtype=np.float64)
    if x2 is not None:
        arr2 = np.asarray(x2, dtype=np.float64)
        if len(arr1) != len(arr2):
            raise ValueError(f"Paired sample length mismatch: {len(arr1)} vs {len(arr2)}")
        diffs = arr1 - arr2
    else:
        diffs = arr1

    # Remove zero differences (Pratt 1959 / standard Wilcoxon convention)
    nonzero_mask = ~np.isclose(diffs, 0.0)
    d = diffs[nonzero_mask]
    n_r = len(d)

    if n_r == 0:
        return {
            "w_stat": 0.0,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "p_exact": 1.0,
            "n_nonzero": 0,
        }

    # Rank absolute differences
    abs_d = np.abs(d)
    ranks = stats.rankdata(abs_d)

    w_plus = float(np.sum(ranks[d > 0]))
    w_minus = float(np.sum(ranks[d < 0]))
    w_min = min(w_plus, w_minus)

    # Check for half-integer ranks resulting from ties
    has_half_ranks = any(not np.isclose(r, np.round(r)) for r in ranks)
    scale = 2 if has_half_ranks else 1
    int_ranks = [int(np.round(r * scale)) for r in ranks]

    total_scaled_rank = sum(int_ranks)

    # Dynamic Programming: compute exact distribution of rank sum under H0
    # Generating function: prod_{i=1}^{n_r} (1 + x^{r_i}) / 2^{n_r}
    dp = np.zeros(total_scaled_rank + 1, dtype=np.float64)
    dp[0] = 1.0

    for r in int_ranks:
        # Backward knapsack step
        dp[r:] += dp[:-r].copy()

    # Normalize by total permutation space 2^{n_r}
    pmf = dp / (2.0 ** n_r)

    alt_clean = alternative.lower().replace("-", ".")
    if alt_clean == "two.sided":
        # Two-sided p-value: 2 * P(W <= w_min)
        scaled_w = int(np.round(w_min * scale))
        p_val = float(min(1.0, 2.0 * np.sum(pmf[: scaled_w + 1])))
        w_stat = w_min
    elif alt_clean == "less":
        # H1: x1 < x2 => diffs < 0 => w_plus is small
        scaled_w = int(np.round(w_plus * scale))
        p_val = float(np.sum(pmf[: scaled_w + 1]))
        w_stat = w_plus
    elif alt_clean == "greater":
        # H1: x1 > x2 => diffs > 0 => w_plus is large
        scaled_w = int(np.round(w_plus * scale))
        p_val = float(np.sum(pmf[scaled_w:]))
        w_stat = w_plus
    else:
        raise ValueError(f"Unknown alternative '{alternative}'. Expected 'two-sided', 'less', or 'greater'.")

    return {
        "w_stat": float(w_stat),
        "w_plus": float(w_plus),
        "w_minus": float(w_minus),
        "p_exact": float(p_val),
        "n_nonzero": int(n_r),
    }


def holm_wilcoxon_test(
    errors_dict: Dict[str, Sequence[float]],
    baseline: str = "pso_tcwavkan",
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Runs pairwise Exact Discrete Wilcoxon Signed-Rank Tests comparing a baseline
    model against multiple competing models with Step-Down Holm-Bonferroni correction.

    Parameters
    ----------
    errors_dict : Dict[str, Sequence[float]]
        Dictionary mapping model names to arrays/sequences of evaluation errors.
    baseline : str, optional
        Key of the baseline model in errors_dict (default 'pso_tcwavkan').
    alternative : str, optional
        Test direction ('two-sided', 'less', or 'greater').
    alpha : float, optional
        Significance threshold for Family-Wise Error Rate control (default 0.05).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        ['model', 'w_stat', 'w_plus', 'w_minus', 'p_raw', 'p_holm', 'significant']
    """
    if baseline not in errors_dict:
        raise KeyError(f"Baseline '{baseline}' not found in errors_dict keys: {list(errors_dict.keys())}")

    base_errors = np.asarray(errors_dict[baseline], dtype=np.float64)
    comparators = [m for m in errors_dict.keys() if m != baseline]

    if len(comparators) == 0:
        return pd.DataFrame(columns=["model", "w_stat", "w_plus", "w_minus", "p_raw", "p_holm", "significant"])

    raw_results = []
    for model_name in comparators:
        comp_errors = np.asarray(errors_dict[model_name], dtype=np.float64)
        w_res = exact_wilcoxon_signed_rank_test(comp_errors, base_errors, alternative=alternative)
        raw_results.append({
            "model": model_name,
            "w_stat": w_res["w_stat"],
            "w_plus": w_res["w_plus"],
            "w_minus": w_res["w_minus"],
            "p_raw": w_res["p_exact"],
        })

    m_tests = len(raw_results)

    # Step-Down Holm-Bonferroni correction
    # Sort indices by ascending p_raw
    sorted_order = sorted(range(m_tests), key=lambda idx: raw_results[idx]["p_raw"])

    p_holm = [0.0] * m_tests
    cum_max = 0.0

    for rank_idx, orig_idx in enumerate(sorted_order):
        # rank_idx is 0-indexed: multiplier is (m_tests - rank_idx)
        multiplier = m_tests - rank_idx
        adj_p = min(1.0, float(raw_results[orig_idx]["p_raw"] * multiplier))
        cum_max = max(cum_max, adj_p)
        p_holm[orig_idx] = cum_max

    records = []
    for idx, r in enumerate(raw_results):
        adj_pval = p_holm[idx]
        records.append({
            "model": r["model"],
            "w_stat": r["w_stat"],
            "w_plus": r["w_plus"],
            "w_minus": r["w_minus"],
            "p_raw": r["p_raw"],
            "p_holm": adj_pval,
            "significant": bool(adj_pval <= alpha),
        })

    return pd.DataFrame(records)


def compute_exact_student_t_ci(
    data: Sequence[float],
    alpha: float = 0.05,
) -> Dict[str, float]:
    """
    Computes exact Student's t_(n-1) confidence intervals for multi-seed runs (n=3, n=5).
    Strictly replaces invalid Gaussian +/- 1.96 * SD and +/- 1.96 * SE.

    Parameters
    ----------
    data : Sequence[float]
        Array of metric values across independent random seeds (n >= 2).
    alpha : float, optional
        Significance level (default 0.05 for 95% confidence intervals).

    Returns
    -------
    Dict[str, float]
        Dictionary with keys:
        ['mean', 'std', 'se', 'df', 't_crit', 'margin', 'ci_lower', 'ci_upper', 'alpha']
    """
    arr = np.asarray(data, dtype=np.float64)
    n = len(arr)
    if n < 2:
        raise ValueError(f"Student's t CI requires at least n >= 2 samples, got n = {n}")

    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1))
    df = n - 1
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))

    if np.isclose(std_val, 0.0, atol=1e-12):
        std_val = 0.0
        se_val = 0.0
        margin = 0.0
    else:
        se_val = float(std_val / np.sqrt(n))
        margin = float(t_crit * se_val)

    return {
        "mean": mean_val,
        "std": std_val,
        "se": se_val,
        "df": df,
        "t_crit": t_crit,
        "margin": margin,
        "ci_lower": mean_val - margin,
        "ci_upper": mean_val + margin,
        "alpha": alpha,
    }
