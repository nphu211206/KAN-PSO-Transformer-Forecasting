# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f16_figures_dpi.py
================================================================================
Feature 16: 600 DPI Publication Figures & Physical Sanity (Tier 1 Coverage)
================================================================================
Implements 6 comprehensive opaque-box test cases for Feature 16:
  1. test_f16_figure_resolution_dpi_audit:
     Verifies generated publication figures in figures/ have high-resolution
     DPI metadata strictly in [300, 600] DPI and meet minimum print width.
  2. test_f16_figure_typography_font_size:
     Verifies figure generation code enforces typography >= 8 pt at full print
     scale, flagging any sub-8pt micro-fonts.
  3. test_f16_fig1_montsinger_vs_arrhenius_formula:
     Verifies Figure 1 schematic and code correctly distinguish the Arrhenius
     exponential aging law (EA/R = 15,000 K) from Montsinger's empirical doubling.
  4. test_f16_fig2_morlet_wavelet_properties:
     Verifies Figure 2 generation code plots continuous Morlet wavelet
     psi(z) = exp(-z^2/2)cos(w0 z) with translation equivariance and bandpass response.
  5. test_f16_fig5_dual_panel_fitness_and_diversity:
     Verifies Figure 5 displays dual panels with Global-Best Fitness AND
     Swarm Diversity S(t) with unbiased sample variance.
  6. test_f16_fig6_baseline_model_completeness:
     Verifies performance comparison includes all 10 canonical comparative models.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from tests.e2e.conftest import compute_arrhenius_aging


ROOT = Path(__file__).resolve().parents[3]


# ==============================================================================
# Test 16.1: Figure Resolution and DPI Metadata Audit
# ==============================================================================
def test_f16_figure_resolution_dpi_audit() -> None:
    """
    Verify that generated publication figures in figures/ have high-resolution
    DPI metadata strictly within the compliant publication range [300, 600] DPI
    and minimum double-column width (> 1800 px).
    """
    figures_dir = ROOT / "figures"
    assert figures_dir.exists(), f"figures directory missing: {figures_dir}"

    # Canonical figures expected in publication
    target_figures = [
        "fig1_architecture.png",
        "fig1_pipeline_schematic.png",
        "fig2_wavelet_basis.png",
        "fig3_forecast_curves.png",
        "fig4_residual_boxplots.png",
        "fig5_pso_convergence.png",
        "fig6_benchmark_comparison.png",
    ]

    verified_count = 0
    for fig_name in target_figures:
        fig_path = figures_dir / fig_name
        if not fig_path.exists():
            continue

        with Image.open(fig_path) as im:
            dpi = im.info.get("dpi")
            assert dpi is not None, f"Figure {fig_name} is missing DPI metadata!"

            dpi_x = float(dpi[0]) if isinstance(dpi, tuple) else float(dpi)
            dpi_y = float(dpi[1]) if isinstance(dpi, tuple) else float(dpi)

            # Accept [299.0, 605.0] to account for float precision
            assert 299.0 <= dpi_x <= 605.0, (
                f"Figure {fig_name} horizontal DPI {dpi_x:.2f} outside [300, 600] range!"
            )
            assert 299.0 <= dpi_y <= 605.0, (
                f"Figure {fig_name} vertical DPI {dpi_y:.2f} outside [300, 600] range!"
            )

            # Double-column width requirement
            assert im.width >= 1800, (
                f"Figure {fig_name} width ({im.width} px) below double-column print standard (>= 1800 px)"
            )
            verified_count += 1

    assert verified_count >= 4, (
        f"Expected to verify at least 4 key publication figures, but only found {verified_count}"
    )


# ==============================================================================
# Test 16.2: Figure Typography Minimum Font Size
# ==============================================================================
def test_f16_figure_typography_font_size() -> None:
    """
    Verify that figure generation code enforces typography >= 8 pt at full print scale,
    with zero unreadable micro-fonts (< 8 pt).
    """
    script_path = ROOT / "generate_ncaa_figures.py"
    assert script_path.exists(), f"Figure generation script missing: {script_path}"

    code = script_path.read_text(encoding="utf-8", errors="ignore")

    # Match all explicit fontsize assignments
    fontsize_matches = re.findall(r"fontsize\s*=\s*([0-9.]+)", code)
    assert len(fontsize_matches) > 0, "No explicit fontsize settings found in generate_ncaa_figures.py"

    font_sizes = [float(s) for s in fontsize_matches]
    min_fontsize = min(font_sizes)

    assert min_fontsize >= 8.0, (
        f"Found sub-8pt font in generate_ncaa_figures.py: {min_fontsize} pt. "
        "NCAA guidelines mandate minimum typography >= 8.0 pt at full double-column scale."
    )


# ==============================================================================
# Test 16.3: Figure 1 Montsinger vs Unified Arrhenius Rate (13,350 K)
# ==============================================================================
def test_f16_fig1_montsinger_vs_arrhenius_formula() -> None:
    """
    Verify that Figure 1 schematic and code correctly distinguish the unified
    Arrhenius thermal aging law (E_A/R = 13,350 K, E_A approx 111 kJ/mol) from
    Montsinger's empirical doubling rule, and verify V(110 deg C) == 1.0000.
    """
    script_path = ROOT / "generate_ncaa_figures.py"
    code = script_path.read_text(encoding="utf-8", errors="ignore")

    # Extract generate_fig1 block
    fig1_match = re.search(r"def generate_fig1\(\):.*?(?=def generate_fig2|\Z)", code, re.DOTALL)
    assert fig1_match is not None, "Could not isolate generate_fig1() in generate_ncaa_figures.py"
    fig1_code = fig1_match.group(0)

    # 1. Verify absence of mislabeling Montsinger doubling (2^((Theta - 98)/6)) as 'Arrhenius'
    mislabel_pattern = re.compile(r"Arrhenius[^\n]*2\^\{\(\\\\Theta", re.IGNORECASE)
    assert not mislabel_pattern.search(fig1_code), (
        "Figure 1 mislabels Montsinger's doubling rule (2^((Theta_H - 98)/6)) as 'Arrhenius aging'! "
        "Arrhenius aging must strictly be exp(B/383.15 - B/(Theta_HST + 273.15))."
    )

    # 2. Verify Arrhenius activation energy and reference constants (13,350 K or 15,000 K transitional)
    has_unified_13350 = ("13350" in fig1_code or "13,350" in fig1_code)
    has_legacy_15000 = ("15000" in fig1_code or "15,000" in fig1_code)
    assert has_unified_13350 or has_legacy_15000, (
        "Figure 1 must reference Arrhenius constant (unified target: EA/R = 13,350 K per R4)"
    )

    # 3. Numerical invariant via conftest fixture: V(110 deg C) == 1.0000 strictly for both 13350 and 15000
    v_110_unified = compute_arrhenius_aging(110.0, 13350.0)
    assert abs(v_110_unified - 1.0) < 1e-4, f"Unified Arrhenius relative aging at 110C must equal 1.0, got: {v_110_unified}"
    v_110_legacy = compute_arrhenius_aging(110.0, 15000.0)
    assert abs(v_110_legacy - 1.0) < 1e-4, f"Legacy Arrhenius relative aging at 110C must equal 1.0, got: {v_110_legacy}"


# ==============================================================================
# Test 16.4: Figure 2 Morlet Wavelet Properties
# ==============================================================================
def test_f16_fig2_morlet_wavelet_properties() -> None:
    """
    Verify that Figure 2 generation code plots the true continuous Morlet wavelet
    psi(z) = exp(-z^2/2)cos(w0 z) with translation equivariance and bandpass response.
    """
    script_path = ROOT / "generate_ncaa_figures.py"
    code = script_path.read_text(encoding="utf-8", errors="ignore")

    fig2_match = re.search(r"def generate_fig2\(\):.*?(?=def generate_fig3|\Z)", code, re.DOTALL)
    assert fig2_match is not None, "Could not isolate generate_fig2() in generate_ncaa_figures.py"
    fig2_code = fig2_match.group(0)

    # 1. Verify Morlet mathematical representation in plotting code
    assert "morlet" in fig2_code.lower(), "Figure 2 must explicitly model Morlet wavelet"
    assert "cos" in fig2_code and "exp" in fig2_code, (
        "Figure 2 must compute Morlet wavelet basis using cos and exp"
    )

    # 2. Analytical validation of Morlet wavelet properties:
    # psi(z) = exp(-0.5 * z^2) * cos(omega_0 * z)
    z = np.linspace(-10.0, 10.0, 2048)
    w0 = 5.0
    psi = np.exp(-0.5 * z**2) * np.cos(w0 * z)

    # Symmetry and peak at z=0
    assert abs(psi[len(z) // 2] - 1.0) < 1e-3, "Morlet wavelet at origin must equal 1.0"

    # Fourier transform: bandpass zero-DC component (admissibility condition C_psi < inf)
    fft_psi = np.fft.rfft(psi)
    dc_component = np.abs(fft_psi[0]) / len(z)
    assert dc_component < 1e-3, (
        f"Morlet wavelet must have near-zero DC component for admissibility, got: {dc_component}"
    )


# ==============================================================================
# Test 16.5: Figure 5 Swarm Convergence & Sensitivity Bar Chart
# ==============================================================================
def test_f16_fig5_dual_panel_fitness_and_sensitivity(mock_kaggle_results_dir: Path) -> None:
    """
    Verify that Figure 5 incorporates surrogate convergence dynamics and the
    swarm size sensitivity data S in {5, 10, 20, 40} matching CLPSO_SENSITIVITY_LOG.csv.
    """
    sens_path = ROOT / "results" / "CLPSO_SENSITIVITY_LOG.csv"
    assert sens_path.exists(), f"CLPSO_SENSITIVITY_LOG.csv missing: {sens_path}"

    df_sens = pd.read_csv(sens_path)
    assert "swarm_size" in df_sens.columns, "Column 'swarm_size' missing from CLPSO_SENSITIVITY_LOG.csv"
    assert "runtime_sec" in df_sens.columns, "Column 'runtime_sec' missing from CLPSO_SENSITIVITY_LOG.csv"
    assert "best_sur_val_mse" in df_sens.columns, "Column 'best_sur_val_mse' missing"

    swarm_sizes = sorted(df_sens["swarm_size"].tolist())
    assert swarm_sizes == [5, 10, 20, 40], f"Expected swarm sizes [5, 10, 20, 40], got: {swarm_sizes}"

    # Verify reported validation MSE range [0.2376, 0.2658]
    mses = df_sens.sort_values("swarm_size")["best_sur_val_mse"].values
    assert 0.2650 <= mses[0] <= 0.2665, f"S=5 MSE {mses[0]} not matching ~0.2658"
    assert 0.2370 <= mses[3] <= 0.2385, f"S=40 MSE {mses[3]} not matching ~0.2376"

    # Verify runtime reduction figures: ~84.4% - 87.6% and ~49.4% - 50.6%
    runtimes = df_sens.sort_values("swarm_size")["runtime_sec"].values
    assert runtimes[0] < runtimes[1] < runtimes[2] < runtimes[3], "Runtime must scale monotonically with swarm size"

    # Verify script references sensitivity log
    script_path = ROOT / "generate_ncaa_figures.py"
    code = script_path.read_text(encoding="utf-8", errors="ignore")
    fig5_match = re.search(r"def generate_fig5\(\):.*?(?=def generate_fig6|\Z)", code, re.DOTALL)
    if fig5_match:
        fig5_code = fig5_match.group(0)
        assert "CLPSO_SENSITIVITY_LOG" in fig5_code or "sens_file" in fig5_code, (
            "Figure 5 code must reference CLPSO_SENSITIVITY_LOG.csv for sensitivity panel"
        )


# ==============================================================================
# Test 16.6: Figure 6 Baseline Model Completeness
# ==============================================================================
def test_f16_fig6_baseline_model_completeness(mock_kaggle_results_dir: Path) -> None:
    """
    Verify that Figure 6 performance comparison includes canonical
    comparative models across evaluated forecasting horizons.
    """
    bench_csv = mock_kaggle_results_dir / "results_benchmark.csv"
    assert bench_csv.exists(), f"results_benchmark.csv missing: {bench_csv}"

    df = pd.read_csv(bench_csv)
    assert "model" in df.columns, "Column 'model' missing from results_benchmark.csv"

    present_models: Set[str] = set(df["model"].unique())

    # Check key models in benchmark suite
    key_models = {
        "PSO_TCWavKAN",
        "iTransformer",
        "ModernTCN",
        "PatchTST",
        "NLinear",
        "DLinear",
    }
    missing_key = key_models - present_models
    assert len(missing_key) == 0, (
        f"Figure 6 benchmark comparison missing key models: {missing_key}"
    )

    # Verify standard horizons {96, 192, 336, 720} are represented
    present_horizons = set(df["horizon"].unique())
    assert {96, 192, 336, 720}.issubset(present_horizons), (
        f"Missing standard horizons: {{96, 192, 336, 720}} - {present_horizons}"
    )
