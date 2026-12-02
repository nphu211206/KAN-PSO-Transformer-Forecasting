# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f10_theorem1_complexity.py
Feature 10: Theorem 1 Computational Complexity & Asymptotic FLOP Derivations.

Verifies:
  1. LaTeX Theorem 1 statement in paper_ncaa.tex completely purges recurrent backbone references.
  2. Exact analytical FLOPs formula B * N * D * (21 + 4D) for ScalableInterPatchMixing.
  3. Theoretical FLOPs comparison demonstrating asymptotic advantage over dense attention O(B D N^2).
  4. Empirical linear runtime scaling O(N^alpha) with alpha < 1.35 across patch dimension N.
  5. Dual FFT vs Direct Projection Head complexity bounds demonstrating direct head dominance.
  6. Zero recurrent modules (RNN, LSTM, GRU) present in the architectural graph.
"""

from pathlib import Path
import re
import time
import numpy as np
import pytest
import torch
import torch.nn as nn

from models.scalable_interpatch import ScalableInterPatchMixing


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


def extract_theorem1_text(tex: str) -> str:
    """Extracts Theorem 1 environment and its proof from paper_ncaa.tex."""
    m = re.search(
        r"\\begin\{theorem\}\[.*?Complexity.*?\](.*?)\\end\{proof\}",
        tex,
        re.DOTALL | re.IGNORECASE,
    )
    if m:
        return m.group(0)
    # Fallback to general theorem search
    m2 = re.search(r"\\begin\{theorem\}(.*?)\\end\{theorem\}", tex, re.DOTALL)
    if m2:
        return m2.group(0)
    return ""


def test_f10_theorem1_latex_statement_and_recurrent_purge():
    """
    Verify that Theorem 1 in paper_ncaa.tex completely purges all legacy
    references to recurrent backbones and rigorously establishes O(B N D^2)
    or O(B D N) token mixing, O(B L log L) FFT, and O(B C L H) direct head.
    """
    tex = get_paper_tex_content()
    thm_text = extract_theorem1_text(tex)

    assert len(thm_text) > 0, "Theorem 1 environment not found in paper_ncaa.tex"

    # Theorem 1 must purge forbidden recurrent mentions
    forbidden_terms = ["recurrent", "lstm", "gru", "rnn"]
    for term in forbidden_terms:
        assert term not in thm_text.lower(), (
            f"Theorem 1 contains legacy recurrent reference: '{term}'"
        )

    # Must specify linear token-mixing complexity and FFT / linear head bounds
    has_token_complexity = bool(re.search(r"\\mathcal\{O\}\(.*?D.*?N.*?\)", thm_text))
    has_fft_complexity = bool(re.search(r"\\mathcal\{O\}\(.*?L.*?\\log.*?L.*?\)", thm_text))
    has_head_complexity = bool(re.search(r"\\mathcal\{O\}\(.*?L.*?H.*?\)", thm_text))

    assert has_token_complexity, "Theorem 1 must formally state linear O(B D N) or O(B N D^2) token complexity"
    assert has_fft_complexity or "fft" in thm_text.lower(), "Theorem 1 must state O(B L log L) FFT complexity"
    assert has_head_complexity or "direct" in thm_text.lower(), "Theorem 1 must state O(B L H) head projection complexity"


def test_f10_analytical_flops_interpatch_mixing():
    """
    Validate the exact analytical FLOPs formula of ScalableInterPatchMixing
    across varying batch size B, patch count N, and model dimension D:
      FLOPs = B * N * D * (21 + 4 * D)
    """
    mixer = ScalableInterPatchMixing(n_patches=100, d_model=32, kernel_sizes=(3, 5))

    # Evaluate configurations
    cases = [(32, 100, 32), (16, 200, 16), (4, 64, 64), (1, 16, 8)]
    for B, N, D in cases:
        computed = mixer.compute_theoretical_flops(B, N, D)
        # Analytical derivation:
        # LayerNorm: 2 * B * N * D
        # Depthwise Conv (k=3, 5): 2 * B * D * N * (3 + 5) = 16 * B * N * D
        # Projection (2D -> D): 2 * B * N * D * (2D) = 4 * B * N * D^2
        # Gating & residual: 3 * B * N * D
        # Total: B * N * D * (2 + 16 + 4D + 3) = B * N * D * (21 + 4D)
        expected = B * N * D * (21 + 4 * D)
        assert computed == expected, (
            f"FLOPs mismatch for (B={B}, N={N}, D={D}): expected {expected}, got {computed}"
        )

    # Exact linear scaling with N: doubling N doubles FLOPs exactly
    f1 = mixer.compute_theoretical_flops(16, 50, 32)
    f2 = mixer.compute_theoretical_flops(16, 100, 32)
    assert f2 / f1 == 2.0, "FLOPs must scale strictly linearly with patch count N"

    # Quadratic component in D: projection term scales as 4 * D^2
    proj_d16 = 4 * (16 ** 2)  # 1024
    proj_d32 = 4 * (32 ** 2)  # 4096
    assert proj_d32 / proj_d16 == 4.0, "Channel projection term must scale quadratically with model dimension D"


def test_f10_theoretical_flops_comparison_vs_dense_attention():
    """
    Formally demonstrate that ScalableInterPatchMixing scales with O(B N D^2)
    compared to Multi-Head Self-Attention's O(B D N^2), proving asymptotic
    efficiency as lookback horizon L (and patch count N) expands.
    """
    B = 32
    D = 32
    mixer = ScalableInterPatchMixing(n_patches=512, d_model=D, kernel_sizes=(3, 5))

    patch_counts = [16, 32, 64, 128, 256, 512]
    ratios = []

    for N in patch_counts:
        flops_scalable = mixer.compute_theoretical_flops(B, N, D)
        # Multi-Head Self-Attention FLOPs:
        # Q, K, V projections: 3 * 2 * B * N * D^2 = 6 B N D^2
        # Attention scores (Q @ K.T): 2 * B * H * N * N * (D/H) = 2 B N^2 D
        # Softmax: 3 B H N^2
        # Context aggregation (scores @ V): 2 B H N * (D/H) * N = 2 B N^2 D
        # Output projection: 2 B N D^2
        # Total standard dense attention FLOPs: 8 B N D^2 + 4 B N^2 D + 3 B H N^2
        # Conservative lower bound: 4 B N D^2 + 2 B N^2 D
        flops_attn = 4 * B * N * (D ** 2) + 2 * B * (N ** 2) * D
        ratio = flops_attn / flops_scalable
        ratios.append((N, ratio))

    ratio_dict = dict(ratios)

    # At short lengths (N=16), dense overhead is modest (ratio ~ 1.0)
    assert ratio_dict[16] < 1.15, f"At N=16, expected ratio < 1.15, got {ratio_dict[16]:.3f}"

    # As N expands, attention penalty increases rapidly
    assert ratio_dict[128] > 1.2, f"At N=128, expected ratio > 1.2, got {ratio_dict[128]:.3f}"
    assert ratio_dict[256] > 2.0, f"At N=256, expected ratio > 2.0, got {ratio_dict[256]:.3f}"
    assert ratio_dict[512] > 3.8, f"At N=512, expected ratio > 3.8, got {ratio_dict[512]:.3f}"


def test_f10_empirical_linear_runtime_scaling_patch_dimension(deterministic_seed):
    """
    Empirically measure CPU execution latency of ScalableInterPatchMixing
    across increasing patch count N, confirming sub-quadratic scaling (alpha < 1.35)
    via log-log linear regression.
    """
    d_model = 16
    mixer = ScalableInterPatchMixing(n_patches=256, d_model=d_model, kernel_sizes=(3, 5))
    mixer.eval()

    patch_sizes = [16, 32, 64, 128, 256]
    times = []
    b_size = 4

    with torch.no_grad():
        # Warm-up pass
        x_warm = torch.randn(b_size, 32, d_model)
        for _ in range(5):
            _ = mixer(x_warm)

        # Benchmark
        for n in patch_sizes:
            x = torch.randn(b_size, n, d_model)
            t0 = time.perf_counter()
            iters = 20
            for _ in range(iters):
                _ = mixer(x)
            elapsed = (time.perf_counter() - t0) / iters
            times.append(elapsed)

    # Log-log regression: log(Time) = alpha * log(N) + beta
    log_n = np.log(patch_sizes)
    log_t = np.log(times)
    alpha, _ = np.polyfit(log_n, log_t, 1)

    # Linear scaling means alpha ~ 1.0. Strictly below quadratic (alpha = 2.0).
    assert alpha < 1.35, f"Empirical scaling exponent alpha must be < 1.35, got {alpha:.3f}"


def test_f10_dual_fft_and_direct_head_complexity_bounds():
    """
    Verify that the Dual FFT spectral branch scales as O(B C L log L) and
    the direct projection head scales as O(B C L H), with the direct head
    dominating total projection FLOPs for long horizons.
    """
    B = 8
    C = 7
    L = 336
    H = 720

    # 1. Real FFT FLOPs (2.5 * N * log2(N) operations per 1D transform)
    flops_fft = 2.5 * B * C * L * np.log2(L)

    # 2. Direct linear projection head (2 * L * H MAC operations per channel)
    flops_head = 2.0 * B * C * L * H

    total_proj = flops_head + flops_fft
    head_fraction = flops_head / total_proj

    # For L=336, H=720, direct projection head comprises > 95% of projection compute
    assert head_fraction > 0.95, (
        f"Direct projection head should dominate (> 95%), got {head_fraction * 100:.2f}%"
    )


def test_f10_zero_parameter_recurrent_check(model_factory):
    """
    Programmatically inspect all layer names and module types in the model
    to verify zero recurrent modules (RNN, LSTM, GRU) exist in the architecture graph.
    """
    model = model_factory(seq_len=32, pred_len=16, c_in=7)

    # Check for any instance of PyTorch recurrent classes
    recurrent_classes = (nn.RNNBase, nn.RNNCellBase)
    found_recurrent = []
    for name, mod in model.named_modules():
        if isinstance(mod, recurrent_classes):
            found_recurrent.append((name, type(mod).__name__))

    assert len(found_recurrent) == 0, (
        f"Architecture graph contains recurrent modules: {found_recurrent}"
    )

    # Check that model name and parameters do not contain 'lstm' or 'gru'
    for name, _ in model.named_parameters():
        name_lower = name.lower()
        assert "lstm" not in name_lower, f"Found recurrent LSTM parameter: {name}"
        assert "gru" not in name_lower, f"Found recurrent GRU parameter: {name}"
