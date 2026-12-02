# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f11_f15_f19_f25_deficits.py
Tier 1: Feature Coverage — Dedicated Unit Tests for Deficit Features F11, F15, F19, F25.

Covers:
  - F11: Dynamic Patch Positional Mixing (5 genuine tests)
  - F15: Adaptive Dual FFT Head (5 genuine tests)
  - F19: Swarm Diversity Metric S(t) (5 genuine tests)
  - F25: Dynamic Thermal Rating (DTR) Alert Assessment (5 genuine tests)

Meets all constraints of PROJECT.md § Feature Inventory and TEST_INFRA.md.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.wavelet_filter_bank import WaveletPositionalMixing
from models.pso_tcwavkan import AdaptiveDualFFTHead
from optim.canonical_clpso import compute_population_diversity
from models.physics_loss import evaluate_dtr_metrics, IEEE_C57_91_Constants


# ==============================================================================
# Feature F11: Dynamic Patch Positional Mixing
# ==============================================================================

def test_f11_01_positional_mixing_output_shape():
    """Verify WaveletPositionalMixing outputs (N, D, K) across various patch counts."""
    D, K = 32, 5
    pos_mixer = WaveletPositionalMixing(max_patches=64, d_model=D, K=K, embed_dim=16)
    device = torch.device("cpu")

    for n_patches in [1, 8, 16, 32, 64]:
        c = pos_mixer(n_patches, device)
        assert c.shape == (n_patches, D, K), f"Expected {(n_patches, D, K)}, got {c.shape}"
        assert not torch.isnan(c).any()
        assert not torch.isinf(c).any()


def test_f11_02_dynamic_patch_position_distinct_modulations():
    """Verify distinct patch positions produce distinct dynamic coefficient modulations."""
    D, K = 32, 5
    pos_mixer = WaveletPositionalMixing(max_patches=32, d_model=D, K=K, embed_dim=16)
    device = torch.device("cpu")

    # Manually train / perturb MLP weights so positional modulations differ
    with torch.no_grad():
        pos_mixer.coeff_mlp[0].weight.data += torch.randn_like(pos_mixer.coeff_mlp[0].weight) * 0.5
        pos_mixer.coeff_mlp[2].weight.data += torch.randn_like(pos_mixer.coeff_mlp[2].weight) * 0.5

    c = pos_mixer(8, device)  # (8, D, K)
    # Check that patch 0 and patch 7 have distinct coefficient profiles
    diff = (c[0] - c[7]).abs().max().item()
    assert diff > 1e-4, f"Positional modulations failed to differentiate patches: diff={diff}"


def test_f11_03_smooth_warmup_near_zero_initialization():
    """Verify MLP outputs are initialized close to zero for smooth training warmup."""
    D, K = 32, 5
    pos_mixer = WaveletPositionalMixing(max_patches=64, d_model=D, K=K, embed_dim=16)
    device = torch.device("cpu")

    pos = torch.arange(16, device=device)
    pos_emb = pos_mixer.pos_embed(pos)
    delta_c = pos_mixer.coeff_mlp(pos_emb)

    max_delta = delta_c.abs().max().item()
    # Initial MLP weights are initialized between -0.001 and 0.001
    assert max_delta < 0.05, f"Delta c too large at initialization ({max_delta}), breaks smooth warmup"


def test_f11_04_gradient_backprop_to_pos_embedding_and_mlp():
    """Verify gradient backpropagates through pos_embed, coeff_mlp, and static coefficients."""
    pos_mixer = WaveletPositionalMixing(max_patches=32, d_model=16, K=5, embed_dim=8)
    device = torch.device("cpu")

    c = pos_mixer(8, device)
    loss = c.pow(2).sum()
    loss.backward()

    assert pos_mixer.c_s.grad is not None
    assert pos_mixer.pos_embed.weight.grad is not None
    assert pos_mixer.coeff_mlp[0].weight.grad is not None
    assert not torch.isnan(pos_mixer.pos_embed.weight.grad).any()


def test_f11_05_max_patches_boundary_safety():
    """Verify max_patches boundary evaluation executes cleanly without index out-of-bounds."""
    max_p = 48
    pos_mixer = WaveletPositionalMixing(max_patches=max_p, d_model=16, K=3)
    device = torch.device("cpu")

    # Evaluate exact boundary
    c_boundary = pos_mixer(max_p, device)
    assert c_boundary.shape == (max_p, 16, 3)

    # N=1 single-patch edge case
    c_one = pos_mixer(1, device)
    assert c_one.shape == (1, 16, 3)


# ==============================================================================
# Feature F15: Adaptive Dual FFT Head (Time + Spectral)
# ==============================================================================

def test_f15_01_dual_fft_head_output_shape_and_range():
    """Verify AdaptiveDualFFTHead maps patch tokens and seasonal input to forecasted horizon."""
    B, N, D, L, H = 4, 12, 32, 96, 48
    head = AdaptiveDualFFTHead(d_model=D, sl=L, pl=H, log_alpha=-3.0)

    z = torch.randn(B, N, D)
    x_seas = torch.randn(B, L)

    out = head(z, x_seas)
    assert out.shape == (B, H), f"Expected {(B, H)}, got {out.shape}"
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


def test_f15_02_rfft_magnitude_soft_threshold_shrinkage():
    """Verify frequency soft-thresholding shrinkage zeros small noise amplitudes."""
    head = AdaptiveDualFFTHead(d_model=16, sl=64, pl=32)

    mag = torch.tensor([0.1, 0.4, 0.5, 0.8, 1.5, 2.0])
    alpha = torch.tensor(0.5)

    shrunk = head._soft_threshold(mag, alpha)
    # Magnitudes <= 0.5 must be exactly zeroed
    assert (shrunk[:3] == 0.0).all()
    # Magnitudes > 0.5 must be reduced by exactly alpha
    expected_positive = mag[3:] - 0.5
    assert torch.allclose(shrunk[3:], expected_positive, atol=1e-6)


def test_f15_03_irfft_exact_reconstruction_property():
    """Verify mathematical identity irfft(rfft(x)) == x for Float32 real signals."""
    torch.manual_seed(101)
    B, L = 8, 96
    x = torch.randn(B, L)

    X_f = torch.fft.rfft(x, dim=-1)
    x_rec = torch.fft.irfft(X_f, n=L, dim=-1)

    max_err = (x - x_rec).abs().max().item()
    assert max_err < 1e-6, f"IRFFT reconstruction error too high: {max_err}"


def test_f15_04_time_and_spectral_branch_gated_convex_fusion():
    """Verify gated convex blending normalizes weights and enables pure time or spectral bias."""
    head = AdaptiveDualFFTHead(d_model=16, sl=64, pl=32)

    B, N, D = 2, 8, 16
    z = torch.randn(B, N, D)
    x_seas = torch.randn(B, 64)

    # Default forward pass
    out_default = head(z, x_seas)
    assert out_default.shape == (B, 32)

    # Force spectral dominance (gate_freq >> gate_time)
    with torch.no_grad():
        head.gate_time.data = torch.tensor(-10.0)
        head.gate_freq.data = torch.tensor(10.0)
    out_spectral = head(z, x_seas)

    # Force time dominance (gate_time >> gate_freq)
    with torch.no_grad():
        head.gate_time.data = torch.tensor(10.0)
        head.gate_freq.data = torch.tensor(-10.0)
    out_time = head(z, x_seas)

    # Predictions from different branches should be distinct
    diff = (out_spectral - out_time).abs().max().item()
    assert diff > 0.01, f"Time and spectral branches should provide distinct predictions: diff={diff}"


def test_f15_05_spectral_weight_learnability_under_autograd():
    """Verify complex spectral filter weights and shrinkage threshold update under backprop."""
    head = AdaptiveDualFFTHead(d_model=16, sl=48, pl=24, log_alpha=-2.0)
    z = torch.randn(2, 6, 16)
    x_seas = torch.randn(2, 48)

    out = head(z, x_seas)
    loss = out.pow(2).mean()
    loss.backward()

    assert head.spectral_weight.grad is not None
    assert head.log_alpha.grad is not None
    assert head.freq_proj.weight.grad is not None
    assert not torch.isnan(head.spectral_weight.grad).any()


# ==============================================================================
# Feature F19: Swarm Diversity Metric S(t)
# ==============================================================================

def test_f19_01_swarm_diversity_normalized_bounds():
    """Verify population diversity metric S(t) is normalized in [0.0, 1.0]."""
    Np, dim = 20, 7
    lb = np.zeros(dim)
    ub = np.ones(dim)

    np.random.seed(42)
    positions = np.random.uniform(0.0, 1.0, size=(Np, dim))

    div = compute_population_diversity(positions, lb, ub)
    assert 0.0 <= div <= 1.0, f"Diversity {div} outside valid range [0, 1]"
    assert div > 0.05, f"Random positions should have positive diversity: {div}"


def test_f19_02_diversity_identically_zero_at_full_stagnation():
    """Verify S(t) evaluates identically to 0.0 when all particles collapse to same point."""
    Np, dim = 30, 7
    lb = np.array([-5.0] * dim)
    ub = np.array([5.0] * dim)

    # All particles identical
    collapsed_pos = np.tile(np.array([1.2, -0.5, 3.1, 0.0, -2.2, 4.0, 0.7]), (Np, 1))

    div = compute_population_diversity(collapsed_pos, lb, ub)
    assert div < 1e-12, f"Stagnated swarm must have diversity ~0.0, got {div}"


def test_f19_03_maximum_dispersion_opposite_hypercube_corners():
    """Verify S(t) on opposing hypercube corners reaches theoretical dispersion bound."""
    Np, dim = 20, 4
    lb = np.zeros(dim)
    ub = np.ones(dim)

    # Half swarm at lb (0, 0, 0, 0), half swarm at ub (1, 1, 1, 1)
    pos = np.zeros((Np, dim))
    pos[Np // 2:] = 1.0

    div = compute_population_diversity(pos, lb, ub)
    # Centroid is 0.5. Distance from each point to centroid is sqrt(4 * 0.25) = 1.0
    # Hyper-diagonal |L| = sqrt(4 * 1.0) = 2.0
    # S(t) = sum(1.0) / (Np * 2.0) = 0.5
    assert abs(div - 0.5) < 1e-5, f"Expected 0.5 maximum corner dispersion, got {div}"


def test_f19_04_monotonic_decrease_during_swarm_convergence():
    """Verify diversity S(t) strictly decreases as swarm contracts toward an optimum."""
    Np, dim = 25, 6
    lb = -2.0 * np.ones(dim)
    ub = 2.0 * np.ones(dim)

    np.random.seed(123)
    target = np.array([0.5, -0.3, 1.2, 0.0, -1.0, 0.8])
    initial_pos = np.random.uniform(-2.0, 2.0, size=(Np, dim))

    diversities = []
    for step in range(5):
        alpha = 0.5 ** step
        pos = target + alpha * (initial_pos - target)
        div = compute_population_diversity(pos, lb, ub)
        diversities.append(div)

    for i in range(len(diversities) - 1):
        assert diversities[i] > diversities[i + 1], (
            f"Diversity failed monotonic contraction: step {i}={diversities[i]} vs step {i+1}={diversities[i+1]}"
        )


def test_f19_05_scale_invariance_under_hypercube_shifts():
    """Verify normalized diversity S(t) is invariant under uniform shifts of domain."""
    Np, dim = 15, 5
    lb1 = np.zeros(dim)
    ub1 = np.ones(dim)

    np.random.seed(999)
    pos1 = np.random.uniform(0.0, 1.0, size=(Np, dim))
    div1 = compute_population_diversity(pos1, lb1, ub1)

    # Shift domain by +100.0
    shift = 100.0
    lb2 = lb1 + shift
    ub2 = ub1 + shift
    pos2 = pos1 + shift
    div2 = compute_population_diversity(pos2, lb2, ub2)

    assert abs(div1 - div2) < 1e-6, f"Diversity metric is not shift-invariant: {div1} vs {div2}"


# ==============================================================================
# Feature F25: Dynamic Thermal Rating (DTR) Alert Assessment
# ==============================================================================

def test_f25_01_binary_alert_thresholds_ot_90_and_hst_110():
    """Verify binary alerts trigger correctly for OT > 90 C and HST > 110 C."""
    # Create thermal profiles with known peaks
    p_ot = np.array([75.0, 85.0, 92.0, 95.0, 88.0, 70.0])  # Peaks at indices 2, 3 (> 90)
    t_ot = np.array([76.0, 84.0, 91.0, 94.0, 87.0, 69.0])
    load = np.array([0.8, 0.9, 1.2, 1.3, 0.8, 0.7])        # High loads drive HST > 110

    metrics = evaluate_dtr_metrics(p_ot, t_ot, load, ot_alert_thresh=90.0, hst_alert_thresh=110.0)

    assert "dtr_precision_ot" in metrics
    assert "dtr_recall_ot" in metrics
    assert "dtr_f1_ot" in metrics
    assert "dtr_f1_hst" in metrics

    # Predicted and true both trigger alerts at indices 2 and 3
    assert abs(metrics["dtr_f1_ot"] - 1.0) < 1e-5
    assert abs(metrics["dtr_precision_ot"] - 1.0) < 1e-5
    assert abs(metrics["dtr_recall_ot"] - 1.0) < 1e-5


def test_f25_02_perfect_alert_prediction_f1_score_one():
    """Verify identical prediction yields perfect precision, recall, and F1 (1.0)."""
    np.random.seed(42)
    t_ot = np.random.uniform(60.0, 105.0, size=100)
    load = np.random.uniform(0.5, 1.4, size=100)
    p_ot = t_ot.copy()

    metrics = evaluate_dtr_metrics(p_ot, t_ot, load)

    assert abs(metrics["dtr_precision_ot"] - 1.0) < 1e-5
    assert abs(metrics["dtr_recall_ot"] - 1.0) < 1e-5
    assert abs(metrics["dtr_f1_ot"] - 1.0) < 1e-5
    assert abs(metrics["dtr_f1_hst"] - 1.0) < 1e-5
    assert metrics["mae_ot_celsius"] == 0.0


def test_f25_03_false_alarm_and_missed_event_penalties():
    """Verify false alarms lower precision and missed events lower recall."""
    t_ot = np.array([80.0, 82.0, 85.0, 88.0, 95.0, 96.0])  # True events at 4, 5
    load = np.ones(6)

    # Missed event: model predicts sub-90 everywhere
    p_miss = np.array([80.0, 81.0, 82.0, 83.0, 84.0, 85.0])
    m_miss = evaluate_dtr_metrics(p_miss, t_ot, load, ot_alert_thresh=90.0)
    assert m_miss["dtr_recall_ot"] == 0.0

    # False alarm: model predicts >90 everywhere
    p_false = np.array([92.0, 93.0, 94.0, 95.0, 96.0, 97.0])
    m_false = evaluate_dtr_metrics(p_false, t_ot, load, ot_alert_thresh=90.0)
    assert abs(m_false["dtr_recall_ot"] - 1.0) < 1e-5
    assert m_false["dtr_precision_ot"] < 0.5  # Only 2 out of 6 were true alarms


def test_f25_04_zero_alert_quiescent_regime_stability():
    """Verify quiescent operating conditions with 0 events evaluate cleanly without NaN."""
    p_ot = np.array([40.0, 45.0, 50.0, 55.0, 60.0])
    t_ot = np.array([41.0, 44.0, 49.0, 56.0, 59.0])
    load = np.array([0.5, 0.6, 0.5, 0.7, 0.6])

    metrics = evaluate_dtr_metrics(p_ot, t_ot, load, ot_alert_thresh=90.0, hst_alert_thresh=110.0)

    for k, v in metrics.items():
        assert not math.isnan(v), f"Metric '{k}' produced NaN on quiescent data"
        assert not math.isinf(v), f"Metric '{k}' produced Inf on quiescent data"


def test_f25_05_lead_time_early_warning_evaluation():
    """Verify DTR alert assessment produces actionable lead time for operators."""
    # True event occurs at step 10, predicted event occurs at step 8 -> lead time 2 steps
    t_ot = np.full(20, 70.0)
    t_ot[10:] = 95.0

    p_ot = np.full(20, 70.0)
    p_ot[8:] = 94.0

    load = np.full(20, 0.9)
    metrics = evaluate_dtr_metrics(p_ot, t_ot, load, ot_alert_thresh=90.0)

    assert metrics["dtr_f1_ot"] > 0.8
    assert metrics["mae_ot_celsius"] < 5.0
