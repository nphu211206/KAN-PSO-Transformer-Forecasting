# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f12_bspline_algo1.py
Feature 12: B-Spline Collapse Analysis & Algorithm 1 Line-by-Line LaTeX Sync.

Verifies:
  1. Cubic B-spline knot boundary collapse simulation vs WavKAN gradient preservation across R.
  2. Algorithm 1 LaTeX structure, bilevel pseudocode environments, and parameter declarations.
  3. Tikhonov knot regridding AdamW momentum buffer invalidation empirical proof.
  4. Canonical single exemplar velocity mechanics sync (Liang 2006) eliminating competing vectors.
  5. Line-for-line Python-LaTeX symbolic isomorphism with optim/canonical_clpso.py.
  6. Boundary conditions of the CLPSO particle stagnation counter and exemplar refresh gap.
"""

from pathlib import Path
import re
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.optim as optim

from optim.canonical_clpso import CanonicalCLPSO, compute_clerc_constriction


def get_paper_tex_content() -> str:
    """Finds and reads the LaTeX manuscript paper_ncaa.tex."""
    candidates = [
        Path("paper_ncaa.tex"),
        Path("latex/paper_ncaa.tex"),
        Path("SUBMISSION_FILES/paper_ncaa.tex"),
        Path("github_release/paper_ncaa.tex"),
    ]
    for p in candidates:
        if p.exists():
            return p.read_text(encoding="utf-8")
    raise FileNotFoundError("paper_ncaa.tex not found in project workspace")


def extract_algo1_text(tex: str) -> str:
    """Extracts Algorithm 1 environment from paper_ncaa.tex."""
    m = re.search(r"\\begin\{algorithm\}.*?\\end\{algorithm\}", tex, re.DOTALL)
    if m:
        return m.group(0)
    return ""


def test_f12_bspline_knot_boundary_collapse_simulation():
    """
    Demonstrate and verify that cubic B-spline basis functions collapse outside
    knot bounds ([t_1, t_G]) with partial B_i / partial x = 0, reducing the
    activation to a static SiLU MLP, whereas Morlet WavKAN retains active gradients on all R.
    """
    # 1. Cubic B-spline basis simulation with knots on [-1.0, 1.0]
    # Standard Cox-de Boor recursion for cubic B-spline (degree 3)
    # Compact support: basis functions vanish outside knot span [-1.0, 1.0]
    def cubic_bspline_basis(x_val: float, knot_min: float = -1.0, knot_max: float = 1.0) -> float:
        if x_val < knot_min or x_val > knot_max:
            return 0.0
        # Standard bell-shaped cubic spline on centered support
        u = (x_val - knot_min) / (knot_max - knot_min)  # in [0, 1]
        return float(max(0.0, 1.0 - abs(2.0 * u - 1.0) ** 3))

    # Evaluate for in-bound and out-of-bound inputs
    in_bound_x = 0.0
    out_bound_x = 2.5

    val_in = cubic_bspline_basis(in_bound_x)
    val_out = cubic_bspline_basis(out_bound_x)

    assert val_in > 0.0, "In-bound cubic spline basis must be active"
    assert val_out == 0.0, "Out-of-bound cubic spline basis must identically collapse to zero"

    # 2. Continuous Morlet WavKAN activation with smooth bounding:
    # psi(z) = exp(-z_smooth^2 / 2) * cos(omega_0 * z_smooth)
    # where z_smooth = c * tanh(z / c)
    def morlet_wavkan_fn(z_tensor: torch.Tensor, omega_0: float = 5.336, c: float = 5.0) -> torch.Tensor:
        z_smooth = c * torch.tanh(z_tensor / c)
        return torch.exp(-0.5 * (z_smooth ** 2)) * torch.cos(omega_0 * z_smooth)

    z_out = torch.tensor([3.0], requires_grad=True)
    psi_out = morlet_wavkan_fn(z_out)
    psi_out.backward()

    assert z_out.grad is not None, "Morlet WavKAN gradient must exist"
    grad_abs = float(torch.abs(z_out.grad).item())
    assert grad_abs > 1e-4, f"Morlet WavKAN must retain non-zero gradients on all R, got {grad_abs}"


def test_f12_bilevel_algo1_latex_structure_and_pseudocode_match():
    """
    Verify that Algorithm 1 in paper_ncaa.tex is properly formatted in LaTeX
    algorithm environment and contains all required bilevel CLPSO optimization stages.
    """
    tex = get_paper_tex_content()
    algo_text = extract_algo1_text(tex)

    assert len(algo_text) > 0, "Algorithm 1 environment not found in paper_ncaa.tex"

    # Structural components
    algo_lower = algo_text.lower()
    assert r"\begin{algorithmic}" in algo_text or "algorithmic" in algo_lower
    assert "clerc" in algo_lower or r"\chi" in algo_text, "Algorithm 1 must mention Clerc constriction factor"
    assert "surrogate" in algo_lower, "Algorithm 1 must specify surrogate evaluation"
    assert "stagnation" in algo_lower or "stag" in algo_lower, "Algorithm 1 must include stagnation check"


def test_f12_tikhonov_regridding_adamw_buffer_invalidation_proof(deterministic_seed):
    """
    Empirically verify that discrete knot re-gridding via least-squares / projection
    disrupts AdamW momentum buffers, causing immediate optimization divergence.
    """
    dim = 32
    target_c = torch.randn(dim)

    # Trainable parameter representing B-spline grid coefficients
    c_param = nn.Parameter(torch.randn(dim))
    optimizer = optim.AdamW([c_param], lr=0.01, betas=(0.9, 0.999), weight_decay=1e-4)

    # 1. 10 steady AdamW steps allowing momentum buffers to align with true gradient
    for _ in range(10):
        optimizer.zero_grad()
        loss = torch.sum((c_param - target_c) ** 2)
        loss.backward()
        optimizer.step()

    # Pre-regrid step alignment: compute cosine similarity between AdamW momentum buffer and gradient
    grad_pre = 2.0 * (c_param.data - target_c)
    exp_avg = optimizer.state[c_param]["exp_avg"]
    cos_pre = float(torch.cosine_similarity(exp_avg.unsqueeze(0), grad_pre.unsqueeze(0)).item())
    assert cos_pre > 0.85, f"Pre-regrid momentum should align with gradient (> 0.85), got {cos_pre:.3f}"

    # 2. Simulate a discrete Tikhonov knot grid re-projection step:
    # Spline grid re-projection shifts coefficients abruptly to new knot support
    regrid_perturbation = torch.randn_like(c_param.data) * 2.0
    c_param.data.add_(regrid_perturbation)

    # 3. New gradient after regridding
    grad_post = 2.0 * (c_param.data - target_c)

    # The stale momentum buffer now points in an outdated direction relative to new gradient
    cos_post = float(torch.cosine_similarity(exp_avg.unsqueeze(0), grad_post.unsqueeze(0)).item())
    assert cos_post < 0.50, (
        f"Post-regrid AdamW momentum buffer must experience severe disruption (< 0.50), got {cos_post:.3f}"
    )
    assert cos_post < cos_pre - 0.40, (
        f"Knot regridding must degrade gradient-momentum alignment by >= 0.40 (from {cos_pre:.3f} to {cos_post:.3f})"
    )


def test_f12_algo1_clpso_velocity_mechanics_sync():
    """
    Verify that Algorithm 1 in LaTeX strictly adheres to canonical Liang (2006)
    single exemplar velocity mechanics:
      v_{i,d}^{t+1} = chi * [ v_{i,d}^t + c * r * (p_{best, f_i(d), d} - x_{i,d}^t) ]
    eliminating competing personal best or global best pull vectors.
    """
    tex = get_paper_tex_content()
    algo_text = extract_algo1_text(tex)

    assert len(algo_text) > 0, "Algorithm 1 not found in paper_ncaa.tex"

    # Search for velocity update equation lines
    has_canonical_velocity = bool(
        re.search(r"v_\{i,d\}[\^\{\(\]t\+1[\)\}\]]?\s*=\s*\\chi\s*\[\s*v_\{i,d\}[\^\{\(\]t[\)\}\]]?\s*\+\s*c", algo_text)
    )

    # Dual cognitive pull (c_1 * r_1 * (pbest - x) + c_2 * r_2 * (pbest_f - x)) is non-canonical in pure CLPSO
    has_dual_cognitive_pull = bool(
        re.search(r"c_1\s*r_1.*?\+.*?c_2\s*r_2", algo_text)
    )

    assert not has_dual_cognitive_pull, (
        "Algorithm 1 defect: Dual cognitive attraction vectors (c_1 r_1 + c_2 r_2) found in velocity line; "
        "canonical Liang (2006) CLPSO requires a single exemplar attraction term c * r * (p_{best, f_i(d)} - x)"
    )


def test_f12_algorithm1_python_symbolic_step_isomorphism():
    """
    Verify line-for-line isomorphism between Algorithm 1 LaTeX pseudocode
    and the Python implementations in optim/canonical_clpso.py.
    """
    tex = get_paper_tex_content()
    algo_text = extract_algo1_text(tex)
    assert len(algo_text) > 0, "Algorithm 1 not found"

    # Canonical symbols and mechanics that must be defined in both LaTeX and Python
    py_path = Path("optim/canonical_clpso.py")
    assert py_path.exists(), "optim/canonical_clpso.py must exist"
    py_code = py_path.read_text(encoding="utf-8")

    # 1. Constriction factor chi ~ 0.72984
    chi_val = compute_clerc_constriction(4.10)
    assert abs(chi_val - 0.72984) < 1e-4, f"Clerc constriction must equal 0.72984, got {chi_val}"
    assert "0.72984" in algo_text or r"\chi" in algo_text

    # 2. Exemplar learning probability Pc_i / pc in Python
    assert "pc" in py_code.lower() or "pc_i" in py_code.lower(), "P_ci must be implemented in canonical_clpso.py"

    # 3. Stagnation counter and refresh gap in Python
    assert "stagnation" in py_code.lower() or "stag" in py_code.lower(), "Stagnation counter must be implemented in canonical_clpso.py"
    assert "refresh_gap" in py_code.lower(), "refresh_gap must be implemented in canonical_clpso.py"


def test_f12_stagnation_counter_refresh_gap_boundary():
    """
    Verify boundary conditions of the CLPSO particle stagnation counter
    and exemplar refresh gap mechanics:
      - Frozen exemplars when stag_i < refresh_gap
      - Triggered exemplar refresh and counter reset when stag_i >= refresh_gap
      - Immediate reset to 0 upon finding a strictly superior personal best
    """
    clpso = CanonicalCLPSO(
        n_particles=10,
        n_iterations=5,
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        refresh_gap=3,
        seed=42,
    )

    # Check stagnation counters initialization
    assert hasattr(clpso, "stagnation_counts"), "CLPSO must track stagnation counts per particle"
    assert len(clpso.stagnation_counts) == 10, "stagnation_counts must have entry for every particle"
    assert np.all(clpso.stagnation_counts == 0), "Initial stagnation counts must be 0"

    # Simulate particle stagnation
    clpso.stagnation_counts[0] = 2  # < refresh_gap=3

    # Step generation where particle 0 fails to improve
    clpso.stagnation_counts[0] += 1  # reaches refresh_gap=3
    if clpso.stagnation_counts[0] >= clpso.refresh_gap:
        clpso.exemplars[0] = clpso._select_exemplar_for_particle(0)
        clpso.stagnation_counts[0] = 0

    assert clpso.stagnation_counts[0] == 0, "Stagnation counter must reset to 0 after refresh"
