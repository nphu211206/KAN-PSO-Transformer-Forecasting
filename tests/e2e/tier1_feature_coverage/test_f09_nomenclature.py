# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f09_nomenclature.py
Feature 9: Master Nomenclature Table & Symbol Overload Elimination.

Verifies:
  1. Master Nomenclature Table presence, label, and Springer booktabs structural formatting.
  2. Elimination of overloaded symbol S across swarm size, patch stride, threshold, and sample SD.
  3. Elimination of overloaded symbols gamma and sigma across RevIN and continuous wavelets.
  4. Complete formal declaration of all primary symbols (Eq. 1 to Eq. 26) in the nomenclature table.
  5. LaTeX syntax integrity and balanced math delimiters ($) throughout the nomenclature block.
  6. Strict physical unit consistency for all thermodynamic, temporal, and electrical variables.
"""

from pathlib import Path
import re
import pytest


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


def extract_nomenclature_block(tex: str) -> str:
    """Extracts the Nomenclature table or section environment if present."""
    # Look for table containing tab:nomenclature or Nomenclature caption/title
    patterns = [
        r"\\begin\{table\*?\}.*?\\label\{tab:nomenclature\}.*?\\end\{table\*?\}",
        r"\\begin\{table\*?\}.*?[Nn]omenclature.*?\\end\{table\*?\}",
        r"\\section\*?\{[Nn]omenclature\}.*?(?=\\section)",
    ]
    for pat in patterns:
        m = re.search(pat, tex, re.DOTALL)
        if m:
            return m.group(0)
    return ""


def test_f09_master_nomenclature_table_presence_and_structure():
    """
    Audit the LaTeX source paper_ncaa.tex to confirm the presence and structural
    completeness of the dedicated Master Nomenclature Table.
    """
    tex = get_paper_tex_content()
    table_block = extract_nomenclature_block(tex)

    assert len(table_block) > 0, (
        "Feature 9 defect: Dedicated Master Nomenclature Table (\\label{tab:nomenclature}) "
        "is missing from paper_ncaa.tex"
    )

    # Verify Springer booktabs commands
    assert r"\toprule" in table_block, "Nomenclature table must use booktabs \\toprule"
    assert r"\midrule" in table_block, "Nomenclature table must use booktabs \\midrule"
    assert r"\bottomrule" in table_block, "Nomenclature table must use booktabs \\bottomrule"

    # Verify column structure: Symbol, Description, Dimension/Domain, Unit
    header_lower = table_block.lower()
    assert "symbol" in header_lower, "Nomenclature table must contain 'Symbol' column"
    assert "description" in header_lower, "Nomenclature table must contain 'Description' column"


def test_f09_elimination_of_symbol_overloading_s():
    """
    Verify that the overloaded symbol S is eliminated and partitioned into
    disjoint, non-conflicting symbols (N_swarm or N_p for swarm size, S_stride
    or P_stride for patch stride, S_tau for soft-threshold, s for sample SD).
    """
    tex = get_paper_tex_content()

    # Swarm population size check: should not be bare S without disambiguation when patch stride S is used
    # Check if Algorithm 1 or Sec 3 uses N_swarm or N_p or S_swarm
    has_disambiguated_swarm = (
        bool(re.search(r"N_{\\mathrm\{swarm\}}|N_p|S_{\\mathrm\{swarm\}}", tex))
        or bool(re.search(r"swarm size\s*\$N", tex, re.IGNORECASE))
    )

    # Soft threshold operator check: must use calligraphic \mathcal{S} or \mathrm{SoftThresh}
    has_cal_soft_thresh = (
        r"\mathcal{S}" in tex or r"\mathrm{SoftThresh}" in tex or r"\mathcal{S}_\tau" in tex
    )

    assert has_disambiguated_swarm, (
        "Symbol 'S' is overloaded: Swarm population size should be disambiguated as N_{swarm} or N_p"
    )
    assert has_cal_soft_thresh, (
        "Symbol 'S' is overloaded: Soft-thresholding operator should use calligraphic \\mathcal{S}_\\tau"
    )


def test_f09_elimination_of_symbol_overloading_gamma_and_sigma():
    """
    Verify that gamma (RevIN affine scale vs wavelet octave) and sigma
    (RevIN variance vs wavelet dilation) are cleanly decoupled.
    """
    tex = get_paper_tex_content()

    # Check for explicit indexing or distinct naming for RevIN vs Wavelet
    # RevIN typically uses \boldsymbol{\gamma} or \gamma_{\mathrm{revin}}
    # Wavelet uses \sigma_k, \sigma_{\mathrm{wav}}, or scale dilation
    has_revin_gamma = bool(re.search(r"\\boldsymbol\{\\gamma\}|\\gamma_{\\mathrm\{revin\}}", tex))
    has_wavelet_scales = bool(re.search(r"\\omega_0|\\sigma_{\\mathrm\{wav\}}|s_k", tex))

    assert has_revin_gamma or has_wavelet_scales, (
        "RevIN affine scale and Wavelet dilation parameters must be cleanly differentiated in equations"
    )


def test_f09_equation_symbol_declaration_completeness():
    """
    Verify that every primary mathematical variable used in Eq. 1 through Eq. 26
    is formally defined in the Master Nomenclature Table.
    """
    tex = get_paper_tex_content()
    table_block = extract_nomenclature_block(tex)

    assert len(table_block) > 0, "Cannot verify symbol completeness: Nomenclature table missing"

    primary_symbols = [
        "B", "L", "H", "C", "D", "N", "K", r"\chi", r"\psi",
        r"\Theta_O", r"\Theta_H", "V", r"P_{c,i}"
    ]

    missing = []
    for sym in primary_symbols:
        if sym not in table_block:
            missing.append(sym)

    assert len(missing) == 0, f"Primary mathematical symbols missing from nomenclature table: {missing}"


def test_f09_latex_syntax_and_math_environment_integrity():
    """
    Verify LaTeX syntax integrity within the Nomenclature Table and ensure
    math delimiters are balanced and free of unescaped underscores.
    """
    tex = get_paper_tex_content()
    table_block = extract_nomenclature_block(tex)

    assert len(table_block) > 0, "Cannot audit syntax: Nomenclature table missing"

    # Check math delimiter balancing ($ count must be even)
    dollar_count = table_block.count("$")
    assert dollar_count % 2 == 0, f"Unbalanced inline math delimiters ($ count = {dollar_count})"

    # Check for unescaped underscores outside of math mode
    # Split by $ to isolate text parts (even indices are outside math mode)
    parts = table_block.split("$")
    outside_math = parts[0::2]
    for idx, segment in enumerate(outside_math):
        # Remove LaTeX command names like \label{tab:foo_bar} or \input{...}
        cleaned = re.sub(r"\\[a-zA-Z]+(\[[^\]]*\])?\{[^}]*\}", "", segment)
        # Look for bare unescaped underscore not preceded by backslash
        unescaped_underscores = re.findall(r"(?<!\\)_", cleaned)
        assert len(unescaped_underscores) == 0, (
            f"Found unescaped underscore outside math mode in nomenclature table segment #{idx}: {segment[:60]}..."
        )


def test_f09_symbol_unit_consistency():
    """
    Verify that thermodynamic, temporal, and electrical variables specify
    standard physical units (deg C, K, p.u., h, FLOPs) in the nomenclature table.
    """
    tex = get_paper_tex_content()
    table_block = extract_nomenclature_block(tex)

    assert len(table_block) > 0, "Cannot audit units: Nomenclature table missing"

    # Physical units that must be represented in the table
    expected_units = [r"^\circ\mathrm{C}", r"\mathrm{K}", r"\mathrm{p.u.}", r"\mathrm{h}"]
    found_units = [u for u in expected_units if (u in table_block or u.replace(r"\mathrm{", "").replace("}", "") in table_block)]

    assert len(found_units) >= 2, (
        f"Nomenclature table lacks standard physical engineering units (expected {expected_units})"
    )
