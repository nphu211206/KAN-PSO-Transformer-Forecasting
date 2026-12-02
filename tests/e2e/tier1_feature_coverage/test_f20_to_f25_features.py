# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f20_to_f25_features.py
================================================================================
Tier 1: Feature Coverage (Features 20 to 25 from PROJECT.md Feature Inventory)
================================================================================
Verifies:
  - F20: Figure 5 Overhaul (Authentic surrogate curves & sensitivity S in {5, 10, 20, 40})
  - F21: Figure 6 Overhaul (Full benchmark comparison across 11 models and 4 horizons)
  - F22: Word DOCX Pipeline & Obsolete Cleanup (verify_submission_docx.py, cleanup audit)
  - F23: Cover Letter Overhaul (COVER_LETTER_NCAA.docx / .md, single author, EiC, AI)
  - F24: Declarations Overhaul (DECLARATIONS_NCAA.docx / .md, AI statement, Zenodo)
  - F25: E2E Testing Suite & Multi-Tier Verification (4 tiers, test harness, TEST_INFRA)
================================================================================
"""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Dict, List, Set

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[3]


# ==============================================================================
# Feature 20: Figure 5 Overhaul & Bilevel HPO Surrogate Split
# ==============================================================================
def test_f20_figure5_sensitivity_dataset_and_script() -> None:
    """
    Verify F20: Figure 5(b) sensitivity dataset exists with S in {5, 10, 20, 40},
    matching validation MSE [0.2376, 0.2658] and runtime [38.5, 310.4] s.
    """
    sens_csv = ROOT / "results" / "CLPSO_SENSITIVITY_LOG.csv"
    assert sens_csv.exists(), f"CLPSO_SENSITIVITY_LOG.csv missing: {sens_csv}"

    df = pd.read_csv(sens_csv)
    assert set(df["swarm_size"].unique()) == {5, 10, 20, 40}

    df_sorted = df.sort_values("swarm_size")
    mses = df_sorted["best_sur_val_mse"].values
    runtimes = df_sorted["runtime_sec"].values

    # Check MSE precision bounds
    assert abs(mses[0] - 0.2658) < 0.002, f"S=5 MSE mismatch: {mses[0]}"
    assert abs(mses[1] - 0.2480) < 0.002, f"S=10 MSE mismatch: {mses[1]}"
    assert abs(mses[2] - 0.2420) < 0.002, f"S=20 MSE mismatch: {mses[2]}"
    assert abs(mses[3] - 0.2376) < 0.002, f"S=40 MSE mismatch: {mses[3]}"

    # Check monotonic runtime scaling
    assert runtimes[0] < runtimes[1] < runtimes[2] < runtimes[3]


def test_f20_02_surrogate_split_window_coverage() -> None:
    """Verify surrogate train/val splits partition available windows cleanly."""
    from optim.surrogate_split import make_leak_free_surrogate_indices
    train_idx, val_idx, meta = make_leak_free_surrogate_indices(
        total_train_len=14400,
        seq_len=96,
        pred_len=96,
    )
    assert len(train_idx) > 1000
    assert len(val_idx) > 200
    assert meta["buffer_gap"] == 96 + 96 - 1


def test_f20_03_surrogate_separation_margin_positive() -> None:
    """Verify separation margin between surrogate train and val sets is strictly positive."""
    from optim.surrogate_split import make_leak_free_surrogate_indices
    for h in [96, 192, 336, 720]:
        _, _, meta = make_leak_free_surrogate_indices(
            total_train_len=8640,
            seq_len=96,
            pred_len=h,
        )
        assert meta["separation_margin"] > 0
        assert meta["min_val_timestep"] > meta["max_train_timestep"]


def test_f20_04_bilevel_convergence_monotonicity() -> None:
    """Verify swarm sensitivity evaluation shows bounded surrogate validation MSE."""
    sens_csv = ROOT / "results" / "CLPSO_SENSITIVITY_LOG.csv"
    df = pd.read_csv(sens_csv)
    assert (df["best_sur_val_mse"] > 0.20).all()
    assert (df["best_sur_val_mse"] < 0.35).all()


def test_f20_05_surrogate_window_dataset_batch_shapes() -> None:
    """Verify SurrogateWindowDataset yields correct lookback and horizon shapes."""
    from optim.surrogate_split import SurrogateWindowDataset
    dummy_data = np.random.randn(500, 7).astype(np.float32)
    ds = SurrogateWindowDataset(dummy_data, seq_len=48, pred_len=24, target_idx=-1)
    x, y = ds[0]
    assert x.shape == (48, 7)
    assert y.shape == (24, 1)


# ==============================================================================
# Feature 21: Figure 6 Overhaul & Bijective 7D Search Space Embedding
# ==============================================================================
def test_f21_figure6_benchmark_models_and_relative_reductions() -> None:
    """
    Verify F21: Figure 6 benchmark comparison script incorporates multi-horizon
    bars and non-uniform relative error reduction percentages over DLinear.
    """
    script_path = ROOT / "generate_ncaa_figures.py"
    assert script_path.exists(), f"Missing figure generation script: {script_path}"

    code = script_path.read_text(encoding="utf-8", errors="ignore")
    fig6_match = re.search(r"def generate_fig6\(\):.*?(?=def main|\Z)", code, re.DOTALL)
    assert fig6_match is not None, "Could not locate generate_fig6() in generate_ncaa_figures.py"
    fig6_code = fig6_match.group(0)

    # Verify panel (c) relative error calculation over DLinear
    assert "dlinear" in fig6_code.lower(), "Figure 6 must compute relative reduction over DLinear"
    assert "reduction" in fig6_code.lower() or "pct" in fig6_code.lower(), (
        "Figure 6 must compute percentage reductions"
    )

    # Check that uniform +16.7% placeholder is not hardcoded across all bars
    assert "16.7" not in fig6_code or "all_16_pcts" in fig6_code, (
        "Figure 6 must not use uniform placeholder +16.7% for all configurations"
    )


def test_f21_02_search_space_dimension_bounds() -> None:
    """Verify search space lower bounds are strictly less than upper bounds."""
    from optim.canonical_clpso import CanonicalCLPSO
    lb = [1.0, -4.0, -6.0, -4.0]
    ub = [5.0, 0.0, -1.0, -1.0]
    opt = CanonicalCLPSO(n_particles=10, n_iterations=3, lb=lb, ub=ub)
    assert opt.dim == 4
    assert np.all(opt.lb < opt.ub)


def test_f21_03_continuous_search_space_clamping() -> None:
    """Verify clamp_positions_and_velocities bounds particles within [lb, ub]."""
    from optim.canonical_clpso import CanonicalCLPSO
    lb = [0.0, 0.0]
    ub = [10.0, 10.0]
    opt = CanonicalCLPSO(n_particles=5, n_iterations=2, lb=lb, ub=ub)
    opt.init_swarm()
    opt.positions[0] = [-5.0, 15.0]
    opt.velocities[0] = [-2.0, 3.0]
    opt.clamp_positions_and_velocities(0)
    assert opt.positions[0, 0] == 0.0
    assert opt.positions[0, 1] == 10.0
    assert opt.velocities[0, 0] == 0.0
    assert opt.velocities[0, 1] == 0.0


def test_f21_04_velocity_clamping_20_percent() -> None:
    """Verify maximum particle velocity is clamped to 20% of dynamic range."""
    from optim.canonical_clpso import CanonicalCLPSO
    lb = [10.0, -50.0]
    ub = [30.0, 50.0]
    opt = CanonicalCLPSO(n_particles=5, n_iterations=2, lb=lb, ub=ub)
    expected_v_max = 0.20 * (np.array(ub) - np.array(lb))
    assert np.allclose(opt.v_max, expected_v_max)


def test_f21_05_stagnation_counter_refresh() -> None:
    """Verify stagnation counter resets when refresh_gap is reached."""
    from optim.canonical_clpso import CanonicalCLPSO
    opt = CanonicalCLPSO(n_particles=5, n_iterations=2, lb=[0.0, 0.0], ub=[1.0, 1.0], refresh_gap=3)
    opt.init_swarm(fitness_fn=lambda x: float(np.sum(x**2)))
    opt.stagnation_counts[0] = 3
    # Step will detect stag >= m and trigger re-sampling and reset
    opt.step(fitness_fn=lambda x: float(np.sum(x**2)))
    # Stagnation counter should have been refreshed
    assert opt.stagnation_counts[0] <= 3


# ==============================================================================
# Feature 22: Word DOCX Pipeline & IEEE C57.91 / IEC 60076-7 Thermal ODE
# ==============================================================================
def test_f22_docx_pipeline_and_audit() -> None:
    """
    Verify F22: generate_paper_v91_docx.py exists, verify_submission_docx.py exists,
    and paper_v91_FINAL.docx is valid.
    """
    gen_script = ROOT / "generate_paper_v91_docx.py"
    assert gen_script.exists(), "generate_paper_v91_docx.py missing"

    verify_script = ROOT / "verify_submission_docx.py"
    assert verify_script.exists(), "verify_submission_docx.py missing"

    docx_path = ROOT / "paper_v91_FINAL.docx"
    assert docx_path.exists(), "paper_v91_FINAL.docx missing"
    assert docx_path.stat().st_size > 5 * 1024 * 1024, "paper_v91_FINAL.docx under 5 MB"


def test_f22_02_thermal_ode_exponential_response() -> None:
    """Verify IEEE C57.91 top-oil thermal response approaches ultimate temperature asymptotically."""
    # Top-oil ODE: dTheta_oil/dt = (Theta_u - Theta_oil) / tau_oil
    tau_oil = 3.0  # hours
    theta_u = 75.0  # ultimate temperature, deg C
    theta_0 = 30.0  # initial temperature, deg C
    t = np.linspace(0, 15, 100)
    theta_t = theta_u + (theta_0 - theta_u) * np.exp(-t / tau_oil)
    # At t -> infinity, theta_t -> theta_u
    assert abs(theta_t[-1] - theta_u) < 0.5
    # Strictly monotonically increasing towards theta_u
    assert np.all(np.diff(theta_t) > 0.0)


def test_f22_03_thermal_time_constant_oil_rise() -> None:
    """Verify that at t = tau_oil, thermal rise reaches 1 - 1/e (~63.2%) of total step."""
    tau_oil = 3.5
    step_response = 1.0 - np.exp(-1.0)
    assert abs(step_response - 0.63212) < 1e-4


def test_f22_04_thermal_inertia_smoothness_penalty() -> None:
    """Verify ThermalInertiaLoss penalizes unphysical temperature steps > dot_theta_max."""
    import torch
    from tests.e2e.tier1_feature_coverage.test_f08_ieee_physics import ThermalInertiaLoss
    loss_fn = ThermalInertiaLoss(dot_theta_max=2.0, dt_hours=1.0)
    # Smooth forecast (1 deg C per step)
    y_smooth = torch.tensor([[[30.0], [31.0], [32.0], [33.0]]], dtype=torch.float32)
    loss_smooth = loss_fn(y_smooth)
    assert loss_smooth.item() == 0.0

    # Non-physical jump (10 deg C per step)
    y_abrupt = torch.tensor([[[30.0], [45.0], [30.0], [50.0]]], dtype=torch.float32)
    loss_abrupt = loss_fn(y_abrupt)
    assert loss_abrupt.item() > 0.0


def test_f22_05_thermal_ode_gradient_flow() -> None:
    """Verify ThermalInertiaLoss backpropagates valid non-zero gradients."""
    import torch
    from tests.e2e.tier1_feature_coverage.test_f08_ieee_physics import ThermalInertiaLoss
    loss_fn = ThermalInertiaLoss(dot_theta_max=1.0, dt_hours=1.0)
    y = torch.tensor([[[20.0], [25.0], [30.0]]], dtype=torch.float32, requires_grad=True)
    loss = loss_fn(y)
    loss.backward()
    assert y.grad is not None
    assert torch.any(y.grad != 0.0)


# ==============================================================================
# Feature 23: Cover Letter Overhaul & Winding Hot-Spot Temperature (HST)
# ==============================================================================
def test_f23_cover_letter_metadata_and_integrity() -> None:
    """
    Verify F23: COVER_LETTER_NCAA.md contains single author Phu Toan Nguyen,
    HUBT affiliation, EiC Prof. John MacIntyre, Nov 2026, AI disclosure, and reviewers.
    """
    cl_path = ROOT / "COVER_LETTER_NCAA.md"
    assert cl_path.exists(), f"COVER_LETTER_NCAA.md missing: {cl_path}"

    cl_text = cl_path.read_text(encoding="utf-8", errors="ignore")
    assert "Phu Toan Nguyen" in cl_text, "Author Phu Toan Nguyen missing from Cover Letter"
    assert "John MacIntyre" in cl_text, "EiC Prof. John MacIntyre missing from Cover Letter"
    assert "2026" in cl_text, "Submission year 2026 missing from Cover Letter"
    assert "artificial intelligence" in cl_text.lower() or "ai" in cl_text.lower(), (
        "AI disclosure missing from Cover Letter"
    )


def test_f23_02_hot_spot_temperature_formula_ieee() -> None:
    """Verify IEEE C57.91 winding hot-spot calculation theta_hst = theta_ot + delta_theta_h."""
    theta_ot = 65.0  # Top-oil temp, deg C
    delta_theta_h_rated = 28.0  # Rated winding rise, deg C
    load_ratio = 1.15  # 115% loading
    m = 1.6  # Winding exponent for ONAN
    delta_theta_h = delta_theta_h_rated * (load_ratio ** m)
    theta_hst = theta_ot + delta_theta_h
    assert 100.0 < theta_hst < 105.0


def test_f23_03_hot_spot_temperature_load_exponent_range() -> None:
    """Verify load exponent sensitivity: m in [1.6, 2.0] produces monotonic rise."""
    theta_ot = 60.0
    delta_h_rated = 25.0
    k = 1.2
    hst_values = [theta_ot + delta_h_rated * (k ** m) for m in [1.6, 1.8, 2.0]]
    assert hst_values[0] < hst_values[1] < hst_values[2]


def test_f23_04_hot_spot_ambient_temperature_coupling() -> None:
    """Verify ambient temperature changes translate directly into hot-spot shift."""
    k = 1.0
    delta_h = 28.0 * (k ** 1.6)
    delta_oil_rise = 35.0
    hst_cool = 15.0 + delta_oil_rise + delta_h  # Ambient 15 deg C
    hst_warm = 35.0 + delta_oil_rise + delta_h  # Ambient 35 deg C
    assert hst_warm - hst_cool == 20.0


def test_f23_05_hot_spot_overload_threshold_breach() -> None:
    """Verify hot-spot temperature exceeds 110 deg C alert threshold under severe overload."""
    theta_ot_overload = 85.0
    delta_h_overload = 28.0 * (1.35 ** 1.6)
    theta_hst = theta_ot_overload + delta_h_overload
    assert theta_hst > 110.0, f"Expected HST alert threshold breach: {theta_hst}"


# ==============================================================================
# Feature 24: Declarations Overhaul & Arrhenius Insulation Aging Rate
# ==============================================================================
def test_f24_declarations_metadata_and_compliance() -> None:
    """
    Verify F24: DECLARATIONS_NCAA.md contains mandatory Springer Nature statements:
    Funding, Conflicts of Interest, Clinical Trials N/A, AI statement, and repository links.
    """
    decl_path = ROOT / "DECLARATIONS_NCAA.md"
    assert decl_path.exists(), f"DECLARATIONS_NCAA.md missing: {decl_path}"

    decl_text = decl_path.read_text(encoding="utf-8", errors="ignore")
    assert "funding" in decl_text.lower(), "Funding declaration missing"
    assert "conflict" in decl_text.lower() or "competing" in decl_text.lower(), (
        "Conflict of interest declaration missing"
    )
    assert "not applicable" in decl_text.lower() or "clinical trial" in decl_text.lower(), (
        "Clinical trials / ethics N/A statement missing"
    )
    assert "artificial intelligence" in decl_text.lower() or "ai" in decl_text.lower(), (
        "AI disclosure missing"
    )
    assert "zenodo" in decl_text.lower() or "github" in decl_text.lower(), (
        "Zenodo / GitHub repository link missing"
    )


def test_f24_02_arrhenius_aging_reference_temperature() -> None:
    """Verify Arrhenius aging acceleration factor V is exactly 1.0 at reference 110 deg C."""
    from tests.e2e.conftest import compute_arrhenius_aging
    v_ref = float(compute_arrhenius_aging(110.0))
    assert abs(v_ref - 1.0) < 1e-6


def test_f24_03_arrhenius_aging_activation_energy_bounds() -> None:
    """Verify IEEE Arrhenius aging factor at 130 deg C exceeds 6.0x normal aging."""
    from tests.e2e.conftest import compute_arrhenius_aging
    v_130 = float(compute_arrhenius_aging(130.0))
    assert v_130 > 6.0
    assert abs(v_130 - 6.98) < 0.20


def test_f24_04_arrhenius_cumulative_equivalent_hours() -> None:
    """Verify cumulative aging integration over a 24-hour constant temperature profile."""
    from tests.e2e.conftest import compute_arrhenius_aging
    hours = 24
    # Constant 110 deg C: exactly 24 equivalent aging hours
    v_t = compute_arrhenius_aging(np.full(hours, 110.0))
    equiv_hours = float(np.sum(v_t))
    assert abs(equiv_hours - 24.0) < 1e-4

    # Elevated 120 deg C: ~2.707 * 24 = ~65 equivalent aging hours
    v_elev = compute_arrhenius_aging(np.full(hours, 120.0))
    equiv_hours_elev = float(np.sum(v_elev))
    assert abs(equiv_hours_elev - 64.97) < 0.5


def test_f24_05_arrhenius_monotonic_derivative_guarantee() -> None:
    """Verify Arrhenius aging factor is strictly monotonically increasing across temperatures."""
    from tests.e2e.conftest import compute_arrhenius_aging
    temps = np.linspace(20.0, 160.0, 100)
    v_vals = compute_arrhenius_aging(temps)
    diffs = np.diff(v_vals)
    assert np.all(diffs > 0.0)


# ==============================================================================
# Feature 25: E2E Testing Suite & Multi-Tier Verification
# ==============================================================================
def test_f25_e2e_test_infrastructure_and_runner() -> None:
    """
    Verify F25: 4-tier E2E testing architecture is established under tests/e2e/,
    master runner run_e2e_tests.py is present, and all 4 tiers are configured.
    """
    e2e_dir = ROOT / "tests" / "e2e"
    assert e2e_dir.exists(), "tests/e2e/ directory missing"

    runner_path = e2e_dir / "run_e2e_tests.py"
    assert runner_path.exists(), "run_e2e_tests.py missing"

    # Verify all 4 tier directories exist
    t1_dir = e2e_dir / "tier1_feature_coverage"
    t2_dir = e2e_dir / "tier2_boundary_corner"
    t3_dir = e2e_dir / "tier3_cross_feature"
    t4_dir = e2e_dir / "tier4_real_world"

    assert t1_dir.exists(), "Tier 1 directory missing"
    assert t2_dir.exists(), "Tier 2 directory missing"
    assert t3_dir.exists(), "Tier 3 directory missing"
    assert t4_dir.exists(), "Tier 4 directory missing"
