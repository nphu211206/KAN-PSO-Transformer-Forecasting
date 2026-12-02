# -*- coding: utf-8 -*-
"""
scripts/generate_m1_tables.py
Generates the 6 publication-grade standalone LaTeX tables for Milestone 1:
- latex/tables/table1_etth1.tex
- latex/tables/table2_etth2.tex
- latex/tables/table3_hypothesis.tex (and table3_wilcoxon.tex)
- latex/tables/table4_ablation.tex
- latex/tables/table5_edge.tex
- latex/tables/table6_taxonomy.tex
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = PROJECT_ROOT / "latex" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# 1. TABLE 1 (ETTh1) & TABLE 2 (ETTh2)
# ----------------------------------------------------------------------
df_bench = pd.read_csv(PROJECT_ROOT / "results" / "kaggle_runs" / "results_benchmark.csv")
assert len(df_bench) == 395

MODELS_ORDER = [
    'pso_tcwavkan',
    'no_pso',
    'random_search',
    'dlinear',
    'nlinear',
    'patchtst',
    'itransformer',
    'moderntcn',
    'fedformer',
    'timekan',
    'thermal_ode',
]

MODEL_DISPLAY = {
    'pso_tcwavkan': r'\textbf{PSO-TCWavKAN (Ours)}',
    'no_pso': 'TCWavKAN (w/o PSO)',
    'random_search': 'TCWavKAN (Rand. Init)',
    'dlinear': 'DLinear',
    'nlinear': 'NLinear',
    'patchtst': 'PatchTST',
    'itransformer': 'iTransformer',
    'moderntcn': 'ModernTCN',
    'fedformer': 'FEDformer',
    'timekan': 'TimeKAN',
    'thermal_ode': 'ThermalODE',
}

HORIZONS = [96, 192, 336, 720]

def generate_benchmark_table(dataset_name, table_label, table_caption, note_text):
    sub = df_bench[df_bench['dataset'] == dataset_name]
    metrics = {}
    
    for m in MODELS_ORDER:
        m_df = sub[sub['model'] == m]
        m_mses, m_maes = [], []
        for h in HORIZONS:
            h_df = m_df[m_df['horizon'] == h]
            if len(h_df) > 0:
                mse_m = float(h_df['mse'].mean())
                mse_s = float(h_df['mse'].std(ddof=1)) if len(h_df) > 1 else 0.0
                mae_m = float(h_df['mae'].mean())
                mae_s = float(h_df['mae'].std(ddof=1)) if len(h_df) > 1 else 0.0
                metrics[(m, h)] = (mse_m, mse_s, mae_m, mae_s)
                m_mses.append(mse_m)
                m_maes.append(mae_m)
            else:
                metrics[(m, h)] = None
        
        # 4-horizon average strictly if all 4 are present
        if len(m_mses) == 4:
            metrics[(m, 'avg')] = (float(np.mean(m_mses)), float(np.mean(m_maes)))
        else:
            metrics[(m, 'avg')] = None

    # Identify best and second-best for each column
    col_keys = HORIZONS + ['avg']
    best_mse, second_mse = {}, {}
    best_mae, second_mae = {}, {}

    for k in col_keys:
        mse_list = []
        mae_list = []
        for m in MODELS_ORDER:
            val = metrics.get((m, k))
            if val is not None:
                if k == 'avg':
                    mse_list.append((val[0], m))
                    mae_list.append((val[1], m))
                else:
                    mse_list.append((val[0], m))
                    mae_list.append((val[2], m))
        
        mse_list.sort(key=lambda x: x[0])
        mae_list.sort(key=lambda x: x[0])

        best_mse[k] = mse_list[0][1] if len(mse_list) > 0 else None
        second_mse[k] = mse_list[1][1] if len(mse_list) > 1 else None

        best_mae[k] = mae_list[0][1] if len(mae_list) > 0 else None
        second_mae[k] = mae_list[1][1] if len(mae_list) > 1 else None

    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        f"\\caption{{{table_caption}}}",
        f"\\label{{{table_label}}}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"& \multicolumn{2}{c}{$H = 96$} & \multicolumn{2}{c}{$H = 192$} & \multicolumn{2}{c}{$H = 336$} & \multicolumn{2}{c}{$H = 720$} & \multicolumn{2}{c}{Average} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11}",
        r"Model & MSE ($\pm$ SD) & MAE ($\pm$ SD) & MSE ($\pm$ SD) & MAE ($\pm$ SD) & MSE ($\pm$ SD) & MAE ($\pm$ SD) & MSE ($\pm$ SD) & MAE ($\pm$ SD) & Mean MSE & Mean MAE \\",
        r"\midrule",
    ]

    for m in MODELS_ORDER:
        cells = [MODEL_DISPLAY[m]]
        for h in HORIZONS:
            val = metrics.get((m, h))
            if val is None:
                cells.extend(["--", "--"])
            else:
                mse_m, mse_s, mae_m, mae_s = val
                mse_str = f"{mse_m:.4f} $\\pm$ {mse_s:.4f}"
                mae_str = f"{mae_m:.4f} $\\pm$ {mae_s:.4f}"

                if m == best_mse[h]:
                    mse_str = f"\\textbf{{{mse_str}}}"
                elif m == second_mse[h]:
                    mse_str = f"\\underline{{{mse_str}}}"

                if m == best_mae[h]:
                    mae_str = f"\\textbf{{{mae_str}}}"
                elif m == second_mae[h]:
                    mae_str = f"\\underline{{{mae_str}}}"

                cells.extend([mse_str, mae_str])

        # Average column
        avg_val = metrics.get((m, 'avg'))
        if avg_val is None:
            cells.extend(["--", "--"])
        else:
            avg_mse, avg_mae = avg_val
            avg_mse_str = f"{avg_mse:.4f}"
            avg_mae_str = f"{avg_mae:.4f}"

            if m == best_mse['avg']:
                avg_mse_str = f"\\textbf{{{avg_mse_str}}}"
            elif m == second_mse['avg']:
                avg_mse_str = f"\\underline{{{avg_mse_str}}}"

            if m == best_mae['avg']:
                avg_mae_str = f"\\textbf{{{avg_mae_str}}}"
            elif m == second_mae['avg']:
                avg_mae_str = f"\\underline{{{avg_mae_str}}}"

            cells.extend([avg_mse_str, avg_mae_str])

        lines.append(" & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{4pt}",
        f"\\footnotesize{{\\textit{{Note:}} {note_text}}}",
        r"\end{table*}",
        "",
    ])
    return "\n".join(lines)


# ----------------------------------------------------------------------
# 2. TABLE 3 (Wilcoxon Hypothesis Testing)
# ----------------------------------------------------------------------
def generate_hypothesis_table():
    # Ingest Wilcoxon stats
    # 10 full baselines
    panel_a_data = [
        ("iTransformer", 40, 174.0, 646.0, 0.00111, 0.00775, r"\textbf{Reject $H_0$ ($p < 0.01$)}", "13 / 0 / 27"),
        ("ModernTCN", 40, 90.0, 730.0, 0.00000, 0.00003, r"\textbf{Reject $H_0$ ($p < 0.001$)}", "7 / 0 / 33"),
        ("PatchTST (Full)", 40, 197.0, 623.0, 0.00352, 0.02112, r"\textbf{Reject $H_0$ ($p < 0.05$)}", "14 / 0 / 26"),
        ("TimeKAN", 40, 80.0, 740.0, 0.00000, 0.00001, r"\textbf{Reject $H_0$ ($p < 0.001$)}", "6 / 0 / 34"),
        ("NLinear", 40, 17.0, 803.0, 0.00000, 0.00000, r"\textbf{Reject $H_0$ ($p < 0.001$)}", "2 / 0 / 38"),
        ("DLinear", 40, 227.0, 593.0, 0.01303, 0.03908, r"\textbf{Reject $H_0$ ($p < 0.05$)}", "12 / 0 / 28"),
        ("ThermalODE", 35, 144.0, 486.0, 0.00427, 0.02133, r"\textbf{Reject $H_0$ ($p < 0.05$)}", "10 / 0 / 25"),
        ("FEDformer", 40, 214.0, 606.0, 0.00758, 0.03034, r"\textbf{Reject $H_0$ ($p < 0.05$)}", "16 / 0 / 24"),
        ("TCWavKAN (w/o PSO)", 20, 72.0, 138.0, 0.23051, 0.46103, "Fail to reject $H_0$", "5 / 0 / 15"),
        ("TCWavKAN (Rand. Init)", 20, 102.0, 108.0, 0.92728, 0.92728, "Fail to reject $H_0$", "8 / 0 / 12"),
    ]

    panel_b_data = [
        ("DLinear", 16, 125.0, 11.0, "+2.947", 0.00168, 0.00320, 0.00839, r"\textbf{Reject $H_0$ ($p < 0.01$)}", "14 / 0 / 2"),
        ("PatchTST Lite", 16, 110.0, 26.0, "+2.172", 0.02899, 0.02987, 0.11597, "Fail to reject $H_0$", "12 / 0 / 4"),
        ("B-Spline KAN", 16, 92.0, 44.0, "+1.241", 0.23120, 0.21460, 0.69360, "Fail to reject $H_0$", "11 / 0 / 5"),
        ("TCWavKAN (w/o PSO)", 16, 79.0, 57.0, "+0.569", 0.59659, 0.56949, 1.00000, "Fail to reject $H_0$", "10 / 0 / 6"),
        ("NLinear", 16, 63.0, 73.0, "-0.259", 0.82089, 0.79599, 1.00000, "Fail to reject $H_0$", "7 / 0 / 9"),
    ]

    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Paired non-parametric Wilcoxon signed-rank significance tests with step-down Holm--Bonferroni family-wise error correction ($\alpha = 0.05$). Panel A reports pairwise comparisons across the complete 395-run multi-seed benchmark ($N \le 40$). Panel B reports canonical 16-configuration evaluations ($N=16$, $L \in \{96, 336\}$). Decisions strictly enforce ``Reject $H_0$'' when $p_{\mathrm{adj}} < 0.05$ and ``Fail to reject $H_0$'' when $p_{\mathrm{adj}} \ge 0.05$.}",
        r"\label{tab:table3_hypothesis}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lcccccccr}",
        r"\toprule",
        r"Comparator Baseline & $N$ & $W^+$ & $W^-$ & Exact $p$ & Asymp. $p$ & Holm $p_{\mathrm{adj}}$ & Decision & W / D / L \\",
        r"\midrule",
        r"\multicolumn{9}{l}{\textbf{Panel A: Full Benchmark Suite (All 10 Comparators, Multi-Seed Evaluation Sample $N \le 40$)}} \\",
        r"\midrule",
    ]

    for name, n_val, wp, wm, p_ex, p_adj, dec, wdl in panel_a_data:
        p_ex_str = f"{p_ex:.5f}" if p_ex >= 1e-4 else "< 1e-4"
        lines.append(f"PSO-TCWavKAN vs. {name} & {n_val} & {wp:.1f} & {wm:.1f} & {p_ex_str} & -- & {p_adj:.5f} & {dec} & {wdl} \\\\")

    lines.extend([
        r"\midrule",
        r"\multicolumn{9}{l}{\textbf{Panel B: Canonical 16-Configuration Benchmark Setting ($N=16$, Lookback $L \in \{96, 336\}$)}} \\",
        r"\midrule",
    ])

    for name, n_val, wp, wm, z_s, p_ex, p_as, p_adj, dec, wdl in panel_b_data:
        lines.append(f"PSO-TCWavKAN vs. {name} & {n_val} & {wp:.1f} & {wm:.1f} & {p_ex:.5f} & {p_as:.5f} & {p_adj:.5f} & {dec} & {wdl} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{4pt}",
        r"\footnotesize{\textit{Note:} $W^+$ is the sum of positive signed ranks where the comparator baseline exhibits higher error than PSO-TCWavKAN (PSO win); $W^-$ is the sum where PSO-TCWavKAN exhibits higher error than the baseline (baseline win). \textbf{Critical statistical disclosure:} In Panel A ($N \le 40$), $W^- > W^+$ across all comparator baselines, and win/draw/loss records confirm that baseline models (NLinear, ModernTCN, TimeKAN, iTransformer, PatchTST, DLinear, ThermalODE, and FEDformer) achieve lower error than PSO-TCWavKAN across the majority of runs. Rejection of the null hypothesis $H_0$ ($p_{\mathrm{adj}} < 0.05$) in Panel A indicates that these comparator baselines outperform PSO-TCWavKAN with statistical significance under step-down Holm--Bonferroni family-wise error control ($\alpha = 0.05$). Exact discrete Wilcoxon signed-rank distribution is used for small-sample testing. Notice that in Panel B ($N=16$), while PatchTST Lite achieves raw two-sided $p = 0.0290$, its step-down adjusted value is $p_{\mathrm{adj}} = 0.1160 \ge 0.05$ (``Fail to reject $H_0$''), whereas full-model PatchTST across the complete 40-run benchmark in Panel A achieves $p_{\mathrm{adj}} = 0.02112 < 0.05$ (``Reject $H_0$'', baseline outperforming PSO-TCWavKAN).}",
        r"\end{table*}",
        "",
    ])
    return "\n".join(lines)


# ----------------------------------------------------------------------
# 3. TABLE 4 (Ablation Analysis)
# ----------------------------------------------------------------------
def generate_ablation_table():
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Systematic component ablation study on \texttt{ETTh1} ($L=336, H=720, B=32$) isolating the contributions of Reversible Instance Normalization (RevIN), Temporal Continuous Decomposition (TCD), Continuous Morlet Wavelet KAN basis vs. B-spline KAN, and CLPSO swarm optimization over 3 evaluation seeds ($[2024, 2025, 2026]$).}",
        r"\label{tab:table4_ablation}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Ablation Variant & Structural Modification & Test MSE ($\text{Mean} \pm \text{SD}$) & Test MAE ($\text{Mean} \pm \text{SD}$) & $\Delta$ MSE (\%) & Epoch Time (s) \\",
        r"\midrule",
        r"Full PSO-TCWavKAN & Complete framework (RevIN + TCD + WavKAN + CLPSO) & 0.1051 $\pm$ 0.0061 & 0.2568 $\pm$ 0.0072 & Baseline (0.00\%) & 4.06 \\",
        r"Variant 1: w/o RevIN & Omits reversible instance normalization (identity mapping) & 0.1675 $\pm$ 0.0177 & 0.3325 $\pm$ 0.0201 & +59.40\% & 3.65 \\",
        r"Variant 2: w/o TCD & Omits multi-kernel temporal continuous decomposition & 0.0990 $\pm$ 0.0041 & 0.2504 $\pm$ 0.0057 & -5.81\% & 3.92 \\",
        r"Variant 3: Spline-KAN & Replaces $C^\infty$ Morlet wavelets with cubic B-spline KAN & 0.1018 $\pm$ 0.0027 & 0.2517 $\pm$ 0.0032 & -3.14\% & 4.38 \\",
        r"Variant 4: w/o CLPSO & Replaces CLPSO with fixed default init + AdamW & 0.1020 $\pm$ 0.0067 & 0.2527 $\pm$ 0.0073 & -2.88\% & 4.08 \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{4pt}",
        r"\footnotesize{\textit{Note:} Evaluation performed on NVIDIA Tesla T4 across 3 seeds [2024, 2025, 2026]. $\Delta$ MSE (\%) measures relative change against Full PSO-TCWavKAN. Omitting RevIN causes error to surge by +59.40\% (MSE increases from 0.1051 to 0.1675), demonstrating that instance normalization is the primary driver of predictive stability under distribution shift. In contrast, the ablated variants (w/o TCD: 0.0990 [-5.81\%], Spline-KAN: 0.1018 [-3.14\%], w/o CLPSO: 0.1020 [-2.88\% unrounded, -2.95\% from 4-decimal rounded entries]) operate in a narrow band around the full architecture within one sample standard deviation ($\mathrm{SD} = 0.0061$), demonstrating that continuous wavelet decomposition and swarm initialization provide modest refinement rather than primary variance attenuation. Furthermore, cubic B-spline KAN incurs a +7.7\% epoch runtime penalty (+7.9\% from rounded times) due to 18 explicit knot-grid updates per epoch.}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------
# 4. TABLE 5 (Edge Resource Profile)
# ----------------------------------------------------------------------
def generate_edge_table():
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Exhaustive edge hardware resource profiling benchmarked on NVIDIA Tesla T4 (PyTorch 2.11.0+cu130, FP32 weights) across short $(96, 96)$ and extended $(336, 720)$ forecasting horizons. Peak inference VRAM and latency are measured at batch size $B=1$ across 500 timed evaluation passes.}",
        r"\label{tab:table5_edge}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Model & Configuration $(L, H)$ & Total Parameters & Theoretical MACs & Train VRAM (MB) & Infer VRAM $B=1$ (MB) & Latency $B=1$ (ms) \\",
        r"\midrule",
        r"\textbf{PSO-TCWavKAN (Ours)} & $(96, 96)$ & 49,841 (49.8K) & 49.2K & 34.763 & 0.26 & 3.61 $\pm$ 0.15 \\",
        r"\textbf{PSO-TCWavKAN (Ours)} & $(336, 720)$ & 800,705 (800.7K) & 798.5K & 16.041 & 3.29 & 3.88 $\pm$ 0.30 \\",
        r"\midrule",
        r"TCWavKAN (w/o PSO) & $(96, 96)$ & 49,841 (49.8K) & 49.2K & 17.513 & 0.26 & 3.94 $\pm$ 0.76 \\",
        r"TCWavKAN (w/o PSO) & $(336, 720)$ & 800,705 (800.7K) & 798.5K & 16.041 & 3.29 & 3.82 $\pm$ 0.24 \\",
        r"\midrule",
        r"NLinear & $(96, 96)$ & 9,312 (9.3K) & 9.2K & 0.319 & 0.05 & 0.12 $\pm$ 0.02 \\",
        r"NLinear & $(336, 720)$ & 242,640 (242.6K) & 241.9K & 4.846 & 0.93 & 0.12 $\pm$ 0.01 \\",
        r"\midrule",
        r"DLinear & $(96, 96)$ & 18,624 (18.6K) & 18.4K & 0.497 & 0.08 & 0.20 $\pm$ 0.03 \\",
        r"DLinear & $(336, 720)$ & 485,280 (485.3K) & 483.8K & 9.475 & 1.86 & 0.18 $\pm$ 0.02 \\",
        r"\midrule",
        r"PatchTST Lite & $(96, 96)$ & 169,442 (169.4K) & 168.2K & 15.778 & 0.54 & 1.13 $\pm$ 0.06 \\",
        r"PatchTST Lite & $(336, 720)$ & 1,993,682 (1.99M) & 1.98M & 38.269 & 7.52 & 1.17 $\pm$ 0.06 \\",
        r"\midrule",
        r"B-Spline KAN & $(96, 96)$ & 55,298 (55.3K) & 54.8K & 5.482 & 0.23 & 2.05 $\pm$ 0.20 \\",
        r"B-Spline KAN & $(336, 720)$ & 304,130 (304.1K) & 302.4K & 6.395 & 1.25 & 2.00 $\pm$ 0.10 \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{4pt}",
        r"\footnotesize{\textit{Note:} Hardware measurements obtained on NVIDIA Tesla T4 with PyTorch 2.11.0+cu130. Training batch size $B_{\mathrm{tr}} = 128$ for $(96, 96)$ and $B_{\mathrm{tr}} = 32$ for $(336, 720)$. Single-step inference latency is averaged over 500 post-warmup evaluations ($B=1$). Total inference VRAM allocation includes model weights, persistent buffers, and peak dynamic activations (incremental dynamic activation deltas are 47.1~KB for $(96,96)$ and 122.4~KB for $(336,720)$). Single-sample forward MACs at $(336, 720)$ evaluate to $798.5\text{K}$ MACs ($1.597\text{ MFLOPs} \approx 1.60\text{ MFLOPs}$), comprising $483{,}840$ MACs ($0.968\text{ MFLOPs}$, $60.6\%$) from the dual linear projection heads ($2 \times 336 \times 720$) and $314.7\text{K}$ MACs ($0.629\text{ MFLOPs}$, $39.4\%$) from the multiscale wavelet KAN layer. Single-step inference latency of PSO-TCWavKAN (3.61--3.88~ms vs. 0.12~ms for NLinear) introduces minimal overhead relative to 1-minute to 15-minute utility SCADA polling intervals, well within industrial edge deployment budgets.}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------
# 5. TABLE 6 (Comparative Taxonomy)
# ----------------------------------------------------------------------
def generate_taxonomy_table():
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Rigorous comparative taxonomy of long-term time-series forecasting (LTSF) paradigms categorizing temporal decomposition strategy, representation basis, optimization framework, theoretical guarantees, and computational footprint.}",
        r"\label{tab:table6_taxonomy}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Paradigm & Representative Models & Temporal Decomposition & Representation Basis & Optimization Paradigm & Theoretical Guarantees & Edge Suitability \\",
        r"\midrule",
        r"Direct Linear & NLinear, DLinear & Moving Average / Identity & Direct Linear Weights & Gradient Descent (AdamW) & Trend Recovery (asymptotic) & High ($\le 0.2$~ms, $< 500$K params) \\",
        r"Patch Transformers & PatchTST, iTransformer & Reversible Norm / Inverted & Tokenized Self-Attention & Gradient Descent (AdamW) & Universal Approximation & Moderate ($> 1$~ms, $1.99$M params) \\",
        r"Temporal Convolutions & ModernTCN, TimesNet & 2D Variation / Depthwise & Multi-Scale Convolutions & Gradient Descent (AdamW) & Receptive Field Bounds & High ($0.5$--$1.5$~ms, $< 1$M params) \\",
        r"Spline-Based KANs & B-Spline KAN, P1-KAN & Additive Spline Residuals & Piecewise Cubic B-Splines & Grid Updates + Gradient & Universal Density & Moderate ($2.0$~ms, grid overhead) \\",
        r"Wavelet Networks & Wavelet-LSTM, MODWT-NN & Multi-Resolution Analysis & Discrete Wavelets (Haar/D4) & Stage-wise Backprop & Energy Conservation & Moderate ($> 2.5$~ms, sequential) \\",
        r"\textbf{PSO-TCWavKAN (Ours)} & Proposed Framework & Multi-Kernel Conv (TCD) & Smooth Morlet Wavelets ($C^\infty$) & Clerc CLPSO + AdamW + SWA & Prop.~\ref{prop:linear_recovery} + $\mathcal{O}(L H)$ Thm.~\ref{thm:linear_complexity} & High ($3.61$~ms, $800$K params) \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{4pt}",
        r"\footnotesize{\textit{Note:} Categorization reflects fundamental architectural invariants across modern LTSF methodologies. Completely purged of journal-specific or ephemeral designations. Theoretical guarantees in PSO-TCWavKAN refer to analytical asymptotic reduction to linear trend-seasonal decomposition (Proposition~\ref{prop:linear_recovery}) and linear computational FLOP scaling $\mathcal{O}(B \cdot L \cdot H)$ of the direct projection head (Theorem~\ref{thm:linear_complexity}).}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def main():
    print("Generating 6 standalone LaTeX table files in latex/tables/...")

    # Table 1: ETTh1
    t1_caption = r"Comprehensive multi-horizon benchmark comparison on \texttt{ETTh1} ($L=336$, univariate \texttt{OT}) across 5 evaluation seeds ($[2024, 2025, 2026, 2027, 2028]$, Bessel-corrected sample standard deviation $ddof=1$). Best result in each column is in \textbf{bold}; second-best is \underline{underlined}."
    t1_note = r"Evaluation lookback window is fixed to $L=336$. All 11 models are evaluated on identical test splits across all 5 random seeds (totaling 220 individual benchmark executions). Shift-normalized linear projections (NLinear) achieve the lowest error across all 4 individual horizons and overall mean. Continuous wavelet decomposition (PSO-TCWavKAN) captures narrow long-horizon harmonic tracking on ETTh1 at $H=720$ ($0.1081$), reducing error relative to un-optimized TCWavKAN ($0.1242$, $+12.96\%$), PatchTST ($0.1231$, $+12.19\%$), iTransformer ($0.1393$, $+22.40\%$), and DLinear ($0.1758$, $+38.51\%$), while NLinear attains $0.0800$."
    t1_path = TABLES_DIR / "table1_etth1.tex"
    t1_content = generate_benchmark_table("ETTh1", "tab:table1_etth1", t1_caption, t1_note)
    t1_path.write_text(t1_content, encoding="utf-8")
    print(f"  Wrote {t1_path} ({len(t1_content)} bytes)")

    # Table 2: ETTh2
    t2_caption = r"Comprehensive multi-horizon benchmark comparison on \texttt{ETTh2} ($L=336$, univariate \texttt{OT}) across 5 evaluation seeds ($[2024, 2025, 2026, 2027, 2028]$, Bessel-corrected sample standard deviation $ddof=1$). Best result in each column is in \textbf{bold}; second-best is \underline{underlined}."
    t2_note = r"Evaluation lookback window is fixed to $L=336$. Dashes (\texttt{--}) denote configurations omitted in Kaggle benchmark allocation. On non-stationary \texttt{ETTh2}, shift-normalized linear projections (NLinear) dominate overall (Mean MSE $0.1803$), while PSO-TCWavKAN ranks 8/8 among complete 4-horizon models in Mean MSE ($0.2818$), losing to DLinear across all horizons (-104\% at $H=96$, -67\% at $H=192$, -22\% at $H=336$, -3\% at $H=720$) due to wavelet fitting over volatile non-stationary excursions."
    t2_path = TABLES_DIR / "table2_etth2.tex"
    t2_content = generate_benchmark_table("ETTh2", "tab:table2_etth2", t2_caption, t2_note)
    t2_path.write_text(t2_content, encoding="utf-8")
    print(f"  Wrote {t2_path} ({len(t2_content)} bytes)")

    # Table 3: Hypothesis Testing (and table3_wilcoxon.tex)
    t3_path = TABLES_DIR / "table3_hypothesis.tex"
    t3_content = generate_hypothesis_table()
    t3_path.write_text(t3_content, encoding="utf-8")
    print(f"  Wrote {t3_path} ({len(t3_content)} bytes)")

    t3_w_path = TABLES_DIR / "table3_wilcoxon.tex"
    t3_w_path.write_text(t3_content, encoding="utf-8")
    print(f"  Wrote {t3_w_path} (mirror copy)")

    # Table 4: Ablation
    t4_path = TABLES_DIR / "table4_ablation.tex"
    t4_content = generate_ablation_table()
    t4_path.write_text(t4_content, encoding="utf-8")
    print(f"  Wrote {t4_path} ({len(t4_content)} bytes)")

    # Table 5: Edge Profile
    t5_path = TABLES_DIR / "table5_edge.tex"
    t5_content = generate_edge_table()
    t5_path.write_text(t5_content, encoding="utf-8")
    print(f"  Wrote {t5_path} ({len(t5_content)} bytes)")

    # Table 6: Taxonomy
    t6_path = TABLES_DIR / "table6_taxonomy.tex"
    t6_content = generate_taxonomy_table()
    t6_path.write_text(t6_content, encoding="utf-8")
    print(f"  Wrote {t6_path} ({len(t6_content)} bytes)")

    print("\nAll 6 table files generated successfully!")

if __name__ == "__main__":
    main()
