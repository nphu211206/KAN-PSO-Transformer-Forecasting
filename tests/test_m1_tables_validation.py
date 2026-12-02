# -*- coding: utf-8 -*-
"""
tests/test_m1_tables_validation.py
Forensic and automated verification test suite for Milestone 1 LaTeX tables:
- latex/tables/table1_etth1.tex
- latex/tables/table2_etth2.tex
- latex/tables/table3_hypothesis.tex (and table3_wilcoxon.tex)
- latex/tables/table4_ablation.tex
- latex/tables/table5_edge.tex
- latex/tables/table6_taxonomy.tex
"""

import os
import re
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "latex" / "tables"

REQUIRED_TABLES = [
    "table1_etth1.tex",
    "table2_etth2.tex",
    "table3_hypothesis.tex",
    "table3_wilcoxon.tex",
    "table4_ablation.tex",
    "table5_edge.tex",
    "table6_taxonomy.tex",
]

def test_all_m1_table_files_exist():
    """Verify all 6 (+1 mirror) table files exist and are non-empty."""
    for tbl in REQUIRED_TABLES:
        p = TABLES_DIR / tbl
        assert p.exists(), f"Missing required table file: {tbl}"
        assert p.stat().st_size > 500, f"Table file suspiciously small: {tbl}"

def test_latex_syntax_and_brace_balance():
    """Verify balanced braces and matching table/tabular environments for all tables."""
    for tbl in REQUIRED_TABLES:
        p = TABLES_DIR / tbl
        text = p.read_text(encoding="utf-8")
        
        # Check brace balance
        depth = 0
        clean_lines = [re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines()]
        clean_text = "\n".join(clean_lines)
        for i, ch in enumerate(clean_text):
            if i > 0 and clean_text[i - 1] == "\\":
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                assert depth >= 0, f"Unmatched closing brace in {tbl} at pos {i}"
        assert depth == 0, f"Unbalanced braces in {tbl} (final depth={depth})"
        
        # Check environment balance
        for env in ["table", "table*", "tabular"]:
            begins = len(re.findall(r"\\begin\{" + re.escape(env) + r"\}", text))
            ends = len(re.findall(r"\\end\{" + re.escape(env) + r"\}", text))
            assert begins == ends, f"Mismatched \\begin{{{env}}} ({begins}) vs \\end{{{env}}} ({ends}) in {tbl}"

def test_jargon_and_venue_purge():
    """Ensure no boastful strings, venue designations, or forbidden phrases are in tables."""
    forbidden = [
        "Targeting NCAA (2026)",
        "NCAA 37 (2025)",
        "NCAA 36 (2024)",
        "NCAA 38 (2026)",
        "Landmark NCAA",
        "Master",
        "shard",
        "[PENDING_KAGGLE_RUN]",
    ]
    for tbl in REQUIRED_TABLES:
        p = TABLES_DIR / tbl
        text = p.read_text(encoding="utf-8")
        for word in forbidden:
            assert word not in text, f"Forbidden word '{word}' found in {tbl}"

def test_table1_table2_data_fidelity():
    """Verify Table 1 and Table 2 numerical fidelity against results_benchmark.csv."""
    df = pd.read_csv(ROOT / "results" / "kaggle_runs" / "results_benchmark.csv")
    assert len(df) == 395

    # Check ETTh1 H=720 values
    t1_text = (TABLES_DIR / "table1_etth1.tex").read_text(encoding="utf-8")
    sub1_720 = df[(df["dataset"] == "ETTh1") & (df["horizon"] == 720)]
    
    pso_mse = sub1_720[sub1_720["model"] == "pso_tcwavkan"]["mse"].mean()
    pso_mae = sub1_720[sub1_720["model"] == "pso_tcwavkan"]["mae"].mean()
    assert f"{pso_mse:.4f}" in t1_text  # 0.1081
    assert f"{pso_mae:.4f}" in t1_text  # 0.2605

    dlin_mse = sub1_720[sub1_720["model"] == "dlinear"]["mse"].mean()
    assert f"{dlin_mse:.4f}" in t1_text  # 0.1758

    patch_mse = sub1_720[sub1_720["model"] == "patchtst"]["mse"].mean()
    assert f"{patch_mse:.4f}" in t1_text  # 0.1231

    itrans_mse = sub1_720[sub1_720["model"] == "itransformer"]["mse"].mean()
    assert f"{itrans_mse:.4f}" in t1_text  # 0.1393

    nopso_mse = sub1_720[sub1_720["model"] == "no_pso"]["mse"].mean()
    assert f"{nopso_mse:.4f}" in t1_text  # 0.1242

    # Check ETTh2 H=720 values
    t2_text = (TABLES_DIR / "table2_etth2.tex").read_text(encoding="utf-8")
    sub2_720 = df[(df["dataset"] == "ETTh2") & (df["horizon"] == 720)]
    pso2_mse = sub2_720[sub2_720["model"] == "pso_tcwavkan"]["mse"].mean()
    assert f"{pso2_mse:.4f}" in t2_text  # 0.3065

def test_table3_wilcoxon_statistical_decisions():
    """Verify Table 3 reports correct Holm adjusted p-values and exact hypothesis decisions."""
    for tbl in ["table3_hypothesis.tex", "table3_wilcoxon.tex"]:
        t3_text = (TABLES_DIR / tbl).read_text(encoding="utf-8")
        
        # PatchTST Lite MUST fail to reject H0
        assert "0.11597" in t3_text or "0.1160" in t3_text
        match_lite = re.search(r"PatchTST Lite.*?([^\\]+)\\\\", t3_text)
        assert match_lite is not None
        assert "Fail to reject" in match_lite.group(0), "PatchTST Lite must be 'Fail to reject H0'"

        # Check full-model Holm p_adj values from R1 line 16
        assert "0.00775" in t3_text  # iTransformer
        assert "0.02112" in t3_text  # PatchTST (full)
        assert "0.02133" in t3_text  # ThermalODE
        assert "0.03034" in t3_text  # FEDformer
        assert "0.03908" in t3_text  # DLinear

        # Check decisions for these 5 are Reject H0
        for m in ["iTransformer", "PatchTST (Full)", "ThermalODE", "FEDformer", "DLinear"]:
            line_m = [l for l in t3_text.splitlines() if f"PSO-TCWavKAN vs. {m}" in l]
            assert len(line_m) >= 1, f"Missing {m} in {tbl}"
            assert "Reject $H_0$" in line_m[0], f"Expected 'Reject $H_0$' for {m}"

def test_table4_ablation_arithmetic_reconciliation():
    """Verify Table 4 reconciles -2.88% vs -2.95% and +7.7% vs +7.9%."""
    t4_text = (TABLES_DIR / "table4_ablation.tex").read_text(encoding="utf-8")
    assert "0.1051" in t4_text
    assert "0.1675" in t4_text
    assert "+59.40" in t4_text
    assert "0.0990" in t4_text
    assert "-5.81" in t4_text
    assert "0.1018" in t4_text
    assert "-3.14" in t4_text
    assert "0.1020" in t4_text
    assert "-2.88" in t4_text
    assert "-2.95" in t4_text
    assert "+7.7" in t4_text or "+7.66" in t4_text
    assert "+7.9" in t4_text or "+7.88" in t4_text

def test_table5_edge_profile_hardware_metrics():
    """Verify Table 5 reports authentic params, VRAM, and latencies from EDGE_PROFILE.csv."""
    t5_text = (TABLES_DIR / "table5_edge.tex").read_text(encoding="utf-8")
    assert "49,841" in t5_text or "49.8K" in t5_text
    assert "800,705" in t5_text or "800.7K" in t5_text
    assert "242,640" in t5_text or "242.6K" in t5_text
    assert "1,993,682" in t5_text or "1.99M" in t5_text
    assert "3.61" in t5_text
    assert "3.88" in t5_text
    assert "0.12" in t5_text

def test_table6_taxonomy_comprehensive_dimensions():
    """Verify Table 6 categorizes modern LTSF architectures across required dimensions."""
    t6_text = (TABLES_DIR / "table6_taxonomy.tex").read_text(encoding="utf-8")
    assert "Direct Linear" in t6_text
    assert "Patch Transformers" in t6_text
    assert "Temporal Convolutions" in t6_text
    assert "Spline-Based KANs" in t6_text
    assert "Wavelet Networks" in t6_text
    assert "PSO-TCWavKAN" in t6_text
    assert "Temporal Decomposition" in t6_text
    assert "Representation Basis" in t6_text
    assert "Optimization Paradigm" in t6_text
    assert "Theoretical Guarantees" in t6_text
