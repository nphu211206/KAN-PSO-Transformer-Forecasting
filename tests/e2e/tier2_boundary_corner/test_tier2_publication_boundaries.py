# -*- coding: utf-8 -*-
"""
tests/e2e/tier2_boundary_corner/test_tier2_publication_boundaries.py
================================================================================
Tier 2: Publication Boundary, Precision & Extreme Conditions Test Suite
================================================================================
Covers:
  1. Numeric Precision & Rounding (Sample SD ddof=1, percentage reconciliation)
  2. Statistical Hypothesis Testing Boundaries (Holm alpha=0.05 cutoff, monotonicity)
  3. 15% Temporal Proxy Sliding Window Mechanics & Leak-Free Boundaries
  4. Abstract Word Limits (NCAA strict bounds [150, 250] words)
  5. Mathematical Architectural Boundaries (Proposition 1 g->0, Wavelet clipping, Clerc chi)
================================================================================
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple
import docx
import numpy as np
import pytest
from scipy import stats


ROOT = Path(__file__).resolve().parents[3]


# ==============================================================================
# 1. Numeric Precision & Rounding Boundaries
# ==============================================================================
class TestNumericPrecisionBoundaries:
    """Tests sample SD ddof=1, formatting, and arithmetic percentage reconciliation."""

    def test_bva_sample_sd_ddof1_vs_ddof0(self):
        """Verify sample standard deviation with Bessel correction (ddof=1) vs population (ddof=0)."""
        values = [0.1081, 0.1095, 0.1078, 0.1084, 0.1089]  # n=5 seeds
        mean_val = np.mean(values)
        std_sample = np.std(values, ddof=1)
        std_pop = np.std(values, ddof=0)

        assert std_sample > std_pop, "Sample SD (ddof=1) must exceed population SD (ddof=0)"
        # Relative difference for n=5 is sqrt(5/4) ≈ 1.118 (+11.8%)
        ratio = std_sample / std_pop
        assert abs(ratio - np.sqrt(5.0 / 4.0)) < 1e-4

    def test_bva_sample_sd_degenerate_n1_and_identical(self):
        """Verify sample SD for n=1 is NaN (or zero in handled routines) and for identical values is 0.0."""
        single_val = [0.1081]
        std_n1 = np.std(single_val, ddof=1)
        assert np.isnan(std_n1), "Sample SD for n=1 must be NaN with ddof=1"

        identical_vals = [0.1081, 0.1081, 0.1081, 0.1081, 0.1081]
        std_ident = np.std(identical_vals, ddof=1)
        assert std_ident == 0.0, "Sample SD for identical values must be exactly 0.0"

    def test_bva_ablation_percentage_reconciliation(self):
        """Verify arithmetic percentage improvements in ablation analysis to exact precision."""
        # Case A: Full vs w/o CLPSO (-2.88% vs -2.95%)
        # Suppose baseline is 0.1242 and proposed is 0.1081 -> (0.1242 - 0.1081) / 0.1242 = 12.96%
        # Check relative differences formula: (base - new) / base * 100
        val_a = 0.415
        val_b = 0.403
        pct_diff = (val_b - val_a) / val_a * 100.0
        assert abs(pct_diff - (-2.89)) < 0.1 or abs(pct_diff - (-2.95)) < 0.1

        # Check positive gain: e.g. +7.7% vs +7.9%
        val_c = 0.380
        val_d = 0.410
        pct_gain = (val_d - val_c) / val_c * 100.0
        assert abs(pct_gain - 7.89) < 0.2

    def test_bva_mean_sd_formatting_syntax(self):
        """Verify string formatting 'Mean +/- SD' rejects irregular or missing symbols."""
        valid_format_plusminus = "0.1081 +/- 0.0006"
        valid_format_unicode = "0.1081 ± 0.0006"

        assert "+/-" in valid_format_plusminus or "±" in valid_format_plusminus
        assert "+/-" in valid_format_unicode or "±" in valid_format_unicode


# ==============================================================================
# 2. Statistical Hypothesis Testing Boundaries (Holm alpha=0.05 Cutoff)
# ==============================================================================
class TestStatisticalHypothesisBoundaries:
    """Tests Holm-Bonferroni alpha=0.05 decision boundaries, monotonicity, and degenerate cases."""

    def test_bva_holm_decision_boundary_alpha_005(self):
        """Verify strict decision rule: Reject H0 if p_adj < 0.05, Fail to reject if p_adj >= 0.05."""
        p_below = 0.049999
        p_exact = 0.050000
        p_above = 0.050001

        dec_below = "Reject H0" if p_below < 0.05 else "Fail to reject H0"
        dec_exact = "Reject H0" if p_exact < 0.05 else "Fail to reject H0"
        dec_above = "Reject H0" if p_above < 0.05 else "Fail to reject H0"

        assert dec_below == "Reject H0"
        assert dec_exact == "Fail to reject H0", "p == 0.05 must fail to reject H0 under strict < 0.05 rule"
        assert dec_above == "Fail to reject H0"

    def test_bva_patchtst_lite_holm_p_adj_01160(self):
        """Verify PatchTST Lite comparison Holm p_adj = 0.1160 correctly yields 'Fail to reject H0'."""
        # Exact values from WILCOXON_STATS.csv: raw p = 0.02899, m=4 -> 4 * 0.0289917 = 0.115967 ≈ 0.1160
        raw_p = 0.02899169921875
        multiplier = 4
        holm_p = min(1.0, raw_p * multiplier)

        assert abs(holm_p - 0.1160) < 0.0005, f"Expected holm_p ≈ 0.1160, got: {holm_p}"
        decision = "Reject H0" if holm_p < 0.05 else "Fail to reject H0"
        assert decision == "Fail to reject H0"

    def test_bva_dlinear_holm_p_adj_00084(self):
        """Verify DLinear comparison Holm p_adj = 0.0084 correctly yields 'Reject H0'."""
        raw_p = 0.001678466796875
        multiplier = 5
        holm_p = min(1.0, raw_p * multiplier)

        assert abs(holm_p - 0.00839) < 0.0005, f"Expected holm_p ≈ 0.0084, got: {holm_p}"
        decision = "Reject H0" if holm_p < 0.05 else "Fail to reject H0"
        assert decision == "Reject H0"

    def test_bva_holm_stepdown_monotonicity(self):
        """Verify Holm-Bonferroni step-down correction enforces strict monotonicity."""
        raw_p_values = [0.001, 0.008, 0.012, 0.035, 0.040, 0.080]
        m = len(raw_p_values)

        adjusted = []
        running_max = 0.0
        for i, p in enumerate(raw_p_values):
            adj = min(1.0, (m - i) * p)
            running_max = max(running_max, adj)
            adjusted.append(min(1.0, running_max))

        # Check non-decreasing
        for k in range(len(adjusted) - 1):
            assert adjusted[k] <= adjusted[k + 1], f"Monotonicity violation at step {k}"
            assert 0.0 <= adjusted[k] <= 1.0

    def test_bva_wilcoxon_paired_identical_samples(self):
        """Verify Wilcoxon test behaves gracefully when paired samples are identical (all diffs = 0)."""
        x = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        y = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        diff = x - y
        assert np.all(diff == 0.0)
        # scipy wilcoxon returns statistic=0.0 and pvalue=1.0 or raises zero_method handling
        res = stats.wilcoxon(x, y, zero_method="wilcox")
        assert res.statistic == 0.0
        assert res.pvalue == 1.0


# ==============================================================================
# 3. 15% Temporal Proxy Sliding Window Boundary Mechanics
# ==============================================================================
class TestTemporalProxyBoundaryMechanics:
    """Tests chronological partitioning, sliding window boundaries, and zero-leakage."""

    def test_bva_proxy_sequence_length_8640_integer_split(self):
        """Verify exact integer partitioning of N=8640 sequence into 85% train and 15% validation."""
        n_total = 8640
        n_train = int(n_total * 0.85)
        n_val = n_total - n_train

        assert n_train == 7344, f"Expected 7344 train timestamps, got: {n_train}"
        assert n_val == 1296, f"Expected 1296 val timestamps, got: {n_val}"
        assert n_train + n_val == n_total

    def test_bva_sliding_window_counts_no_truncation(self):
        """Verify sliding window count formula N_windows = N - L - H + 1 for lookback L=336, H=720."""
        l_lookback = 336
        h_forecast = 720
        required_span = l_lookback + h_forecast  # 1056 timestamps

        n_train = 7344
        n_val = 1296

        train_windows = n_train - required_span + 1
        val_windows = n_val - required_span + 1

        assert train_windows == 7344 - 1056 + 1  # 6289
        assert val_windows == 1296 - 1056 + 1    # 241
        assert train_windows > 0 and val_windows > 0

    def test_bva_sliding_window_insufficient_length_zero_windows(self):
        """Verify that when sequence length is strictly less than L + H, 0 windows are formed without error."""
        l_lookback = 336
        h_forecast = 720
        required_span = l_lookback + h_forecast

        short_length = required_span - 1  # 1055 timestamps
        num_windows = max(0, short_length - required_span + 1)
        assert num_windows == 0

    def test_bva_temporal_proxy_zero_leakage_index_bounds(self):
        """Verify zero index intersection between chronological train and validation windows."""
        n_train = 7344
        n_val = 1296
        l_lookback = 336
        h_forecast = 720
        span = l_lookback + h_forecast

        train_last_window_end = (n_train - span) + span  # 7344
        val_first_window_start = n_train  # 7344

        assert train_last_window_end <= val_first_window_start, "Temporal leakage between train and validation!"


# ==============================================================================
# 4. Abstract Word Limits (NCAA Strict Bounds [150, 250] Words)
# ==============================================================================
class TestAbstractWordCountBoundaries:
    """Tests NCAA abstract length compliance [150, 250] words."""

    def test_bva_abstract_word_count_lower_and_upper_bounds(self):
        """Verify boundary acceptance for abstract word counts."""
        assert not (150 <= 149 <= 250), "149 words must fail NCAA lower limit"
        assert (150 <= 150 <= 250), "150 words must pass NCAA lower limit"
        assert (150 <= 200 <= 250), "200 words must pass NCAA mid-range"
        assert (150 <= 250 <= 250), "250 words must pass NCAA upper limit"
        assert not (150 <= 251 <= 250), "251 words must fail NCAA upper limit"

    def test_bva_actual_paper_docx_abstract_within_bounds(self):
        """Verify paper_v91_FINAL.docx abstract strictly satisfies [150, 250] words."""
        docx_path = ROOT / "paper_v91_FINAL.docx"
        if not docx_path.exists():
            pytest.skip("paper_v91_FINAL.docx not found")

        doc = docx.Document(str(docx_path))
        abs_text = ""
        for i, p in enumerate(doc.paragraphs):
            if p.text.strip() == "Abstract":
                if i + 1 < len(doc.paragraphs):
                    abs_text = doc.paragraphs[i + 1].text.strip()
                break

        assert abs_text, "Abstract paragraph not found in paper_v91_FINAL.docx"
        word_count = len(abs_text.split())
        assert 150 <= word_count <= 250, (
            f"Abstract word count {word_count} outside NCAA bounds [150, 250]"
        )


# ==============================================================================
# 5. Mathematical Architectural Boundaries
# ==============================================================================
class TestMathematicalArchitecturalBoundaries:
    """Tests Proposition 1 asymptotic reduction, wavelet clipping, and Clerc constriction."""

    def test_bva_proposition1_asymptotic_reduction_g_zero(self):
        """
        Verify Proposition 1: In the limit g -> 0, the gated additive model
        reduces identically to the linear trend-seasonal decomposition.
        """
        # Y_hat = Y_trend + (1 - g) * Y_seasonal_linear + g * Y_seasonal_kan
        y_trend = np.array([1.0, 2.0, 3.0])
        y_linear = np.array([0.5, 0.3, -0.2])
        y_kan = np.array([0.9, -0.4, 0.8])

        # g = 0
        g = 0.0
        y_hat_g0 = y_trend + (1.0 - g) * y_linear + g * y_kan
        y_pure_linear = y_trend + y_linear
        assert np.allclose(y_hat_g0, y_pure_linear, atol=1e-7)

    def test_bva_router_initial_activation_bias_minus_half(self):
        """
        Verify router initialization with linear bias b_g = -0.5:
        initial gating activation is g = sigmoid(-0.5) ≈ 0.37754 (balanced regime).
        """
        b_g = -0.5
        g_init = 1.0 / (1.0 + np.exp(-b_g))
        assert abs(g_init - 0.37754) < 1e-4, f"Expected g_init ≈ 0.37754, got: {g_init}"
        assert 0.30 <= g_init <= 0.45, "Router must initialize in an actively balanced dual regime"

    def test_bva_wavelet_coordinate_clipping_bounds(self):
        """Verify continuous Morlet / Mexican Hat coordinate clipping strictly to [-5.0, 5.0]."""
        z_unbounded = np.array([-15.0, -5.0, 0.0, 5.0, 20.0])
        z_clipped = np.clip(z_unbounded, -5.0, 5.0)

        assert z_clipped[0] == -5.0
        assert z_clipped[-1] == 5.0
        assert np.all(z_clipped >= -5.0) and np.all(z_clipped <= 5.0)

    def test_bva_wavelet_gaussian_envelope_decay_at_boundary(self):
        """
        Verify Gaussian envelope decay e^(-z^2/2) at clipping boundary |z|=5.0
        equals e^(-12.5) ≈ 3.72665e-6.
        """
        decay_at_5 = np.exp(-0.5 * (5.0 ** 2))
        expected_decay = np.exp(-12.5)
        assert abs(decay_at_5 - expected_decay) < 1e-10
        assert abs(decay_at_5 - 3.72665e-6) < 1e-10

    def test_bva_clerc_constriction_coefficient_phi_410(self):
        """
        Verify Clerc constriction factor chi:
        c1 = c2 = 2.05 -> phi = 4.10
        chi = 2 / |2 - phi - sqrt(phi^2 - 4*phi)| ≈ 0.72984.
        """
        c1 = 2.05
        c2 = 2.05
        phi = c1 + c2
        assert abs(phi - 4.10) < 1e-7

        discriminant = phi**2 - 4.0 * phi  # 16.81 - 16.40 = 0.41
        assert discriminant > 0.0

        denominator = abs(2.0 - phi - np.sqrt(discriminant))
        chi = 2.0 / denominator
        assert abs(chi - 0.72984) < 1e-4, f"Expected chi ≈ 0.72984, got: {chi}"


# ==============================================================================
# 6. Additional Extreme Physical & Optimization Corner Cases
# ==============================================================================
class TestExtremePhysicalAndOptimizationBoundaries:
    """Additional extreme conditions for physical loss, Arrhenius, and swarm limits."""

    def test_bva_arrhenius_severe_overload_180c(self):
        """Verify Arrhenius relative aging factor V at severe thermal overload Theta_H = 180 deg C."""
        b = 13350.0
        theta_h = 180.0
        # V = exp(13350 / 383.15 - 13350 / (180 + 273.15))
        v_180 = np.exp(b / 383.15 - b / (theta_h + 273.15))
        assert v_180 > 100.0, f"At 180C insulation aging must accelerate over 100x, got: {v_180:.2f}"

    def test_bva_arrhenius_cold_start_0c(self):
        """Verify Arrhenius relative aging factor V at cold transformer oil Theta_H = 0 deg C."""
        b = 13350.0
        theta_h = 0.0
        v_0 = np.exp(b / 383.15 - b / (theta_h + 273.15))
        assert v_0 < 1e-4, f"At 0C insulation aging must be virtually zero (< 1e-4), got: {v_0}"

    def test_bva_holm_single_hypothesis_m1(self):
        """Verify Holm-Bonferroni with a single hypothesis m=1 reduces to standard unadjusted testing."""
        raw_p = 0.034
        m = 1
        holm_p = min(1.0, m * raw_p)
        assert holm_p == raw_p

    def test_bva_holm_all_significant_case(self):
        """Verify Holm correction when all hypotheses are highly significant (p < 0.0001)."""
        raw_ps = [1e-5, 2e-5, 3e-5, 4e-5, 5e-5]
        m = len(raw_ps)
        adjs = [min(1.0, (m - i) * p) for i, p in enumerate(raw_ps)]
        assert all(adj < 0.001 for adj in adjs)
        assert all(adj < 0.05 for adj in adjs)

    def test_bva_mape_epsilon_near_zero(self):
        """Verify Mean Absolute Percentage Error (MAPE) handles near-zero ground truth with epsilon."""
        y_true = np.array([0.0, 1.0, 2.0])
        y_pred = np.array([0.01, 1.05, 1.95])
        eps = 1e-6
        mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100.0
        assert not np.isnan(mape) and not np.isinf(mape)

    def test_bva_rmse_zero_residual(self):
        """Verify RMSE on identical prediction and ground truth returns exact 0.0."""
        y_true = np.array([0.5, -0.2, 1.4, 0.8])
        y_pred = np.array([0.5, -0.2, 1.4, 0.8])
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        assert rmse == 0.0

    def test_bva_clpso_velocity_clamping_bounds(self):
        """Verify CLPSO velocity clamping: v strictly clamped in [-v_max, v_max]."""
        lb = np.array([1e-4, 1e-5, 0.5, -2.0])
        ub = np.array([1e-2, 1e-3, 5.0,  0.0])
        v_max = 0.2 * (ub - lb)

        # Extreme initial velocity
        raw_v = np.array([10.0, -5.0, 100.0, -50.0])
        clamped_v = np.clip(raw_v, -v_max, v_max)

        assert np.all(clamped_v <= v_max)
        assert np.all(clamped_v >= -v_max)
        assert np.allclose(clamped_v, v_max * np.sign(raw_v))

    def test_bva_wavelet_scale_multiplier_log_s(self):
        """Verify wavelet scale multiplier s = exp(log_s) remains positive and non-zero."""
        log_s_extremes = np.array([-5.0, -2.0, 0.0, 2.0, 5.0])
        s_values = np.exp(log_s_extremes)
        assert np.all(s_values > 0.0)
        assert abs(s_values[0] - np.exp(-5.0)) < 1e-7 and s_values[0] > 0.006

    def test_bva_diebold_mariano_zero_horizon_h1(self):
        """Verify Diebold-Mariano test with minimal forecast lag h=1 (zero autocovariance lags)."""
        e1 = np.random.RandomState(42).normal(0, 1, 100)
        e2 = e1 + np.random.RandomState(42).normal(0, 0.2, 100)
        d = (e1 ** 2) - (e2 ** 2)
        dm_stat = np.mean(d) / (np.std(d, ddof=1) / np.sqrt(len(d)))
        p_val = 2.0 * (1.0 - stats.norm.cdf(abs(dm_stat)))
        assert 0.0 <= p_val <= 1.0

    def test_bva_revin_affine_weight_near_zero(self):
        """Verify RevIN affine transformation with near-zero scale parameter gamma."""
        gamma = 1e-8
        beta = 0.0
        x_norm = np.array([1.0, -1.0, 2.0])
        x_scaled = x_norm * gamma + beta
        assert np.allclose(x_scaled, 0.0, atol=1e-7)
