# -*- coding: utf-8 -*-
"""
pipeline/seeding.py — Standardized Reproducibility and Statistical Critical Value Suite.

Provides:
  - Canonical benchmark random seeds (5 independent replicates for NCAA Q1 standards).
  - Deterministic random state seeding across Python random, NumPy, PyTorch CPU/CUDA,
    cuDNN, and DataLoader workers.
  - Exact Student's t critical values and confidence interval calculation with Bessel
    sample standard deviation (ddof=1), eliminating incorrect normal-approximation
    (+/- 1.96 SD) claims for small sample sizes (n=3 or n=5).
"""

from typing import Any, Dict, List, Optional, Sequence, Union
import math
import os
import random
import numpy as np
import scipy.stats as st
import torch


# Canonical 5-seed benchmark standard for NCAA Q1
STANDARD_SEEDS: List[int] = [2024, 2025, 2026, 2027, 2028]
BENCHMARK_SEEDS_3: List[int] = [2024, 2025, 2026]
SMOKE_SEEDS_2: List[int] = [2024, 2025]

# Precomputed exact Student's t critical values for 95% two-sided CI (alpha = 0.05)
# Key: degrees of freedom (df = n - 1), Value: t_{0.025, df}
STUDENTS_T_CRITICAL_VALUES: Dict[int, float] = {
    1: 12.706,   # n = 2, df = 1  (Exact: 12.70620)
    2: 4.303,    # n = 3, df = 2  (Exact: 4.30265)
    3: 3.182,    # n = 4, df = 3  (Exact: 3.18245)
    4: 2.776,    # n = 5, df = 4  (Exact: 2.77645)
    5: 2.571,    # n = 6, df = 5  (Exact: 2.57058)
    6: 2.447,    # n = 7, df = 6  (Exact: 2.44691)
    7: 2.365,    # n = 8, df = 7  (Exact: 2.36462)
    8: 2.306,    # n = 9, df = 8  (Exact: 2.30600)
    9: 2.262,    # n = 10, df = 9 (Exact: 2.26216)
    10: 2.228,   # n = 11, df = 10
    15: 2.131,   # n = 16, df = 15
    20: 2.086,   # n = 21, df = 20
    25: 2.060,   # n = 26, df = 25
    29: 2.045,   # n = 30, df = 29 (Exact: 2.04523)
    30: 2.042,   # n = 31, df = 30
}

# Alias for backward compatibility
STUDENT_T_95_CRITICAL = STUDENTS_T_CRITICAL_VALUES


def set_seed(seed: int, deterministic: bool = True) -> torch.Generator:
    """
    Set full system random seeds across Python, NumPy, PyTorch CPU/GPU,
    and enforce cuDNN determinism.

    Parameters
    ----------
    seed : int
        Integer seed value.
    deterministic : bool
        If True, enforce deterministic cuDNN backend algorithms and disable benchmarking.

    Returns
    -------
    gen : torch.Generator
        Initialized CPU PyTorch generator for DataLoader reproducibility.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass

    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


# Alias for explicit semantic naming
seed_everything = set_seed


def seed_worker(worker_id: int) -> None:
    """
    DataLoader worker initialization function for deterministic multiprocessing.

    Parameters
    ----------
    worker_id : int
        Subprocess worker identifier provided by PyTorch DataLoader.
    """
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_student_t_critical_value(df: int, confidence: float = 0.95) -> float:
    """
    Compute or retrieve exact two-sided Student's t critical value for given df and confidence.

    Parameters
    ----------
    df : int
        Degrees of freedom (n - 1).
    confidence : float
        Two-sided confidence level (default: 0.95).

    Returns
    -------
    t_crit : float
        Critical value t_{(1+conf)/2, df}.
    """
    if df < 1:
        raise ValueError(f"Degrees of freedom must be >= 1, got {df}")

    if abs(confidence - 0.95) < 1e-6 and df in STUDENTS_T_CRITICAL_VALUES:
        return STUDENTS_T_CRITICAL_VALUES[df]

    alpha = 1.0 - confidence
    return float(st.t.ppf(1.0 - alpha / 2.0, df=df))


def compute_confidence_interval(
    data: Sequence[Union[float, int]],
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """
    Compute sample mean, Bessel-corrected sample standard deviation (ddof=1),
    standard error of the mean (SE), exact Student's t critical value,
    margin of error (ME), and two-sided confidence interval.

    Parameters
    ----------
    data : Sequence[float or int]
        Observed sample values (e.g. test MSE across n seeds).
    confidence : float
        Confidence level in (0, 1) (default: 0.95).

    Returns
    -------
    stats : Dict[str, Any]
        Dictionary containing:
        - 'n': sample size
        - 'df': degrees of freedom (n - 1)
        - 'mean': sample mean
        - 'std': Bessel-corrected sample standard deviation (ddof=1)
        - 'se': standard error of the mean (std / sqrt(n))
        - 't_crit': exact Student's t critical value
        - 'me': margin of error (t_crit * se)
        - 'ci_low': lower confidence bound (mean - me)
        - 'ci_high': upper confidence bound (mean + me)
        - 'formatted': human-readable summary string
    """
    arr = np.asarray(data, dtype=np.float64)
    n = len(arr)

    if n == 0:
        return {
            "n": 0,
            "df": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "se": float("nan"),
            "t_crit": float("nan"),
            "me": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "formatted": "N/A (empty sample)",
        }

    if n == 1:
        val = float(arr[0])
        return {
            "n": 1,
            "df": 0,
            "mean": val,
            "std": float("nan"),
            "se": float("nan"),
            "t_crit": float("nan"),
            "me": float("nan"),
            "ci_low": val,
            "ci_high": val,
            "formatted": f"{val:.4f} (n=1, CI undefined)",
        }

    df = n - 1
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    se = std / math.sqrt(n)

    t_crit = get_student_t_critical_value(df, confidence=confidence)
    me = t_crit * se
    ci_low = mean - me
    ci_high = mean + me

    return {
        "n": n,
        "df": df,
        "mean": mean,
        "std": std,
        "se": se,
        "t_crit": t_crit,
        "me": me,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "formatted": f"{mean:.4f} +/- {std:.4f} (95% CI: [{ci_low:.4f}, {ci_high:.4f}])",
    }


# Semantic alias
compute_sample_stats_with_ci = compute_confidence_interval
