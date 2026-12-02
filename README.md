# PSO-TCWavKAN: Swarm-Optimized Temporal Continuous Wavelet Kolmogorov–Arnold Networks for Power Transformer Thermal Dynamics Forecasting

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11+cu130-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Target Journal: NCAA](https://img.shields.io/badge/Target%20Journal-Neural%20Computing%20%26%20Applications-003366?style=for-the-badge)](https://link.springer.com/journal/521)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**Official PyTorch implementation, 365-test E2E verification suite, 513-row provenance archive, 600 DPI publication figures, and Springer Nature NCAA submission package**

**Author:** [Phu Toan Nguyen](mailto:nphu211206@gmail.com)  
*Faculty of Information Technology, Hanoi University of Business and Technology (HUBT), Hanoi 100000, Vietnam*  
ORCID iD: [0009-0005-0529-2131](https://orcid.org/0009-0005-0529-2131)

---

## Executive Summary

Accurately forecasting oil-immersed power transformer top-oil temperature (`OT`) across multi-day horizons ($H \in \{96, 192, 336, 720\}$ hours) underpins cellulose insulation aging monitoring under IEEE Std C57.91-2011 / IEC Std 60076-7:2018 and utility Dynamic Thermal Rating (DTR).

**PSO-TCWavKAN** investigates replacing discrete B-spline grid updates with infinitely differentiable ($C^\infty$) continuous Morlet wavelet KAN blocks over a 1-octave dyadic frequency range ($\gamma_{\mathrm{wav}} = 0.25$ across $k \in \{-2, \dots, 2\}$, quarter-octave resolution) with smooth hyperbolic tangent coordinate bounding $z_{\mathrm{smooth}} = 5.0 \tanh(z / 5.0)$, addressing the B-spline *Grid Update Dilemma* (optimizer momentum resets and compact-support boundary gradient vanishing). The framework couples:

1. **Invertible RevIN with Detached Statistics & Denominator Clamping** ($\epsilon_{\gamma_{\mathrm{RevIN}}} = 10^{-4}$).
2. **Multi-Kernel Symmetric Moving-Average Decomposition** ($k \in \{25, 49\}$) with linear macro-trend and seasonal anchors.
3. **Scale-Adaptive Patch Tokenization & Depthwise Inter-Patch Mixing** ($\mathcal{O}(B D N)$ token-mixing backbone complexity and $\mathcal{O}(B \cdot L \cdot H)$ projection scaling; **Remark 2** / `thm:linear_complexity` in `paper_ncaa.tex`, consuming $798.5\text{K MACs} = 1.597\text{ MFLOPs}$ at $L=336, H=720$, split $60.6\%$ dual linear heads / $39.4\%$ wavelet KAN backbone).
4. **Float32 Adaptive Dual FFT Spectral Head & Instance-Adaptive Neural Router** (bias initialized at $b_{g,2} = -0.5, g^{(0)} \approx 0.3775$) satisfying asymptotic DLinear subspace recovery as $g \to 0$ (**Proposition 1** / **Remark 1**, `prop:linear_recovery` in `paper_ncaa.tex`).
5. **Leak-Free Clerc-Constrained CLPSO Pre-Optimization** ($\chi \approx 0.72984$, $c_1=c_2=2.05$, $N_{\mathrm{swarm}}=20$, $G_{\max}=5$) evaluated strictly within the training partition ($t \le 8,640$, 85/15 surrogate split with separation gap $\Delta = L + H - 1$).

![Architectural Schematic](figures/fig1_architecture.png)

---

## Empirical Benchmark Findings & Inductive Bias Diagnostics

All experiments evaluate univariate top-oil temperature (`OT`, $C=1$) under canonical 12/4/4-month ETT splits (`train` $[0, 8640)$, `val` $[8640-L, 11520)$, `test` $[11520-L, 14400)$) with `StandardScaler` fit strictly on $[0, 8640)$ and Bessel-corrected sample standard deviation (`ddof=1`). Full provenance across all experimental scopes is recorded in [`results/EXPERIMENT_PROVENANCE_MANIFEST.csv`](results/EXPERIMENT_PROVENANCE_MANIFEST.csv) and [`AUDIT_RESPONSE_REPORT.md`](AUDIT_RESPONSE_REPORT.md).

### 1. Comprehensive 395-Run Multi-Seed Suite ($L=336$, 11 Models, 5 Seeds `{2024..2028}`)

Consistent with the diagnostic paradigm of Zeng et al. (AAAI 2023), the multi-seed evaluation reveals an unambiguous dual regime in transformer thermal dynamics:

- **Overall Linear Dominance (`NLinear`):** Across all horizons and both datasets (Tables 1–2 in [`paper_ncaa.tex`](paper_ncaa.tex)), shift-normalized linear projections (`NLinear`) establish the lowest overall error:
  - **`ETTh1` ($L=336$):** `NLinear` achieves mean MSE **0.0711** (MAE **0.2086**; lowest at every horizon: $0.0537, 0.0694, 0.0813, 0.0800$) vs. `TimeKAN` (0.0784 / 0.2194), `ModernTCN` (0.0845 / 0.2283), and `PSO-TCWavKAN` (**0.0876** / **0.2335**).
  - **`ETTh2` ($L=336$):** `NLinear` achieves mean MSE **0.1803** (MAE **0.3356**), followed by `iTransformer` (0.1836 / 0.3412) and `ModernTCN` (0.1858 / 0.3436). On volatile, non-stationary `ETTh2`, `PSO-TCWavKAN` records mean MSE **0.2818** (MAE **0.4339**), ranking **8/8** among complete 4-horizon models and trailing `DLinear` (0.2043) across all horizons ($-104\%$ at $H=96$, $-67\%$ at $H=192$, $-22\%$ at $H=336$, $-3\%$ at $H=720$).
- **Non-Parametric Significance (Table 3 Panel A, $N \le 40$):** Paired two-sided Wilcoxon signed-rank tests with Holm–Bonferroni correction confirm $W^- > W^+$ across comparator baselines (`NLinear`: 2/0/38 W/D/L, $W^+=17.0, W^-=803.0, p_{\mathrm{adj}} < 0.001$; `TimeKAN`: 6/0/34, $p_{\mathrm{adj}} = 0.00001$; `ModernTCN`: 7/0/33, $p_{\mathrm{adj}} = 0.00003$; `iTransformer`: 13/0/27, $p_{\mathrm{adj}} = 0.00775$; `PatchTST (Full)`: 14/0/26, $p_{\mathrm{adj}} = 0.02112$; `DLinear`: 12/0/28, $p_{\mathrm{adj}} = 0.03908$; `ThermalODE`: 10/0/25, $p_{\mathrm{adj}} = 0.02133$; `FEDformer`: 16/0/24, $p_{\mathrm{adj}} = 0.03034$), establishing that these baselines achieve statistically significantly lower error across the aggregate 395-run benchmark.
- **Long-Horizon Harmonic Advantage (`ETTh1` $H=720$):** Under steady diurnal periodicity on `ETTh1` at extended horizon $H=720$, continuous wavelet decomposition effectively tracks multi-frequency thermal harmonics, attaining MSE **0.1081 ± 0.0138** and improving over un-optimized `TCWavKAN (w/o PSO)` (0.1242, +12.96%), `PatchTST` (0.1231, +12.19%), `iTransformer` (0.1393, +22.40%), and `DLinear` (0.1758, +38.51%), while `NLinear` attains 0.0800 ± 0.0006.
- **Component Ablation (Table 4 / `results/ABLATION_RESULTS.csv`, `ETTh1` $L=336, H=720$, 3 seeds):** Reversible Instance Normalization (RevIN) is the primary driver of accuracy—omitting RevIN increases test MSE by **+59.40%** ($0.1051 \to 0.1675$). Ablated variants (`w/o TCD`: $0.0990 \pm 0.0041$, `Spline-KAN`: $0.1018 \pm 0.0027$, `w/o CLPSO`: $0.1020 \pm 0.0067$) fall within one standard deviation ($\mathrm{SD}=0.0061$) of Full `PSO-TCWavKAN` ($0.1051 \pm 0.0061$), while continuous wavelets eliminate the 18 discrete knot-grid updates (+7.7% epoch runtime penalty, 4.38 s vs. 4.06 s) required by B-splines.

### 2. Canonical 16-Configuration Lookback Suite & Edge Footprint (`results/MASTER_BENCHMARK_RESULTS.csv`, `results/EDGE_PROFILE.csv`)

Evaluated across 16 configurations ($L \in \{96, 336\}$, $H \in \{96, 192, 336, 720\}$, `ETTh1` & `ETTh2`, 6 models, 3 seeds `{2024, 2025, 2026}`, dual NVIDIA Tesla T4, PyTorch 2.11.0+cu130):

| Metric / Scope | Verified Result |
| :--- | :--- |
| **16-Config Mean MSE / MAE** | `NLinear` (0.1298 / 0.2748), `TCWavKAN (No PSO)` (0.1301 / 0.2766), **`PSO-TCWavKAN Master` (0.1312 / 0.2774)**, `B-Spline KAN` (0.1322 / 0.2803), `PatchTST Lite` (0.1386 / 0.2853), `DLinear` (0.1568 / 0.3025) |
| **vs. Co-Evaluated `DLinear` (Panel B, $N=16$)** | **+13.22%** mean MSE reduction (up to **+49.92%** at `ETTh1` $L=96, H=720$); **14 / 0 / 2** W/D/L; $W^+=125.0, W^-=11.0, z=+2.947$; $p_{\mathrm{exact}} = 0.00168$, Holm $p_{\mathrm{adj}} = 0.00839$ |
| **vs. `PatchTST Lite` (Panel B, $N=16$)** | **+4.14%** mean MSE reduction; **12 / 0 / 4** W/D/L; $W^+=110.0, W^-=26.0$; $p_{\mathrm{exact}} = 0.02899$, Holm $p_{\mathrm{adj}} = 0.11597$ (fail to reject $H_0$) |
| **Edge Footprint (Table 5 / `EDGE_PROFILE.csv`, Tesla T4)** | `PSO-TCWavKAN`: **49.8K–800.7K** params (49,841 at $(96,96)$; 800,705 at $(336,720)$ vs. `PatchTST Lite` 1.99M and `NLinear` 9.3K–242.6K); **0.26–3.29 MB** total peak inference VRAM ($B=1$, incremental dynamic activation deltas **47.1–122.4 KB**; vs. `NLinear` 0.05–0.93 MB and `PatchTST Lite` 0.54–7.52 MB); **16.041–34.763 MB** peak train VRAM; **3.61–3.88 ms** latency ($B=1$); **49.2K–798.5K MACs** |

---

## Repository Structure

```text
.
├── models/                                  # Core neural architectures & IEEE thermal physics
│   ├── pso_tcwavkan.py                      # Unified PSO-TCWavKAN architecture & aliases
│   ├── revin.py                             # Detached-moment Invertible RevIN with safe denominator
│   ├── wavelet_filter_bank.py               # C^inf continuous Morlet/MexHat/DoG wavelet filter bank
│   ├── scalable_interpatch.py               # O(B*D*N) depthwise separable inter-patch mixing
│   ├── physics_loss.py                      # IEEE Std C57.91 / IEC 60076-7 thermal ODE & Arrhenius aging
│   └── baselines/                           # NLinear, DLinear, PatchTST, iTransformer, ModernTCN, TimeKAN, etc.
├── optim/                                   # Swarm & bilevel hyperparameter optimization
│   ├── canonical_clpso.py                   # Clerc-constrained CLPSO (chi = 0.72984) & diversity metric
│   ├── bilevel_optimizer.py                 # 7D structural bilevel optimization over unit hypercube
│   ├── surrogate_split.py                   # Leak-free trailing-buffer surrogate train/val splitter
│   ├── fair_compute_benchmark.py            # Equal-budget HPO comparison harness
│   └── optuna_tpe.py                        # Optuna TPE comparator
├── pipeline/                                # Data loading, training, profiling & hypothesis testing
│   ├── dataset.py                           # Chronological 12/4/4 ETT loaders (S, MS, M)
│   ├── trainer.py                           # Deterministic AMP/SWA training loop
│   ├── seeding.py                           # 5-seed reproducibility & exact Student's t CI utilities
│   ├── stats_suite.py                       # Wilcoxon, Diebold-Mariano HAC, Friedman, Nemenyi CD
│   └── profiling.py                         # MACs, parameter counts, CUDA peak VRAM, latency profiler
├── scripts/                                 # Benchmarking, provenance, figures & data discovery
│   ├── forecast_archives/                   # Operational NWP weather, TSO load & leak-free rolling hindcast
│   ├── generate_m1_tables.py                # Generates LaTeX Tables 1-6 from verified CSVs
│   ├── generate_provenance_manifest.py      # Builds 513-row EXPERIMENT_PROVENANCE_MANIFEST.csv
│   └── ...                                  # DTR evaluation, Spearman audit & repository mining scripts
├── tests/                                   # Automated verification & 365-test E2E suite (pytest)
│   ├── e2e/                                 # 4-tier opaque-box E2E suite (365/365 tests)
│   │   ├── conftest.py                      # Adaptive model factory, telemetry fixtures & seeding
│   │   ├── run_e2e_tests.py                 # Unified 4-tier E2E CLI runner
│   │   ├── e2e_summary.json                 # Structured scorecard (collected=365, passed=365, failed=0)
│   │   └── tier1..tier4/                    # Feature coverage, BVA stress, cross-feature & real-world tests
│   ├── verification/                        # Algebra, Morlet stability, Clerc stability & scaling checks
│   ├── test_challenger_m6_benchmarks.py     # Option A 144-NPZ, ddof=1 & Wilcoxon-Holm verifier
│   ├── test_forecast_archives.py            # Criterion C NWP error & rolling-origin causality tests
│   ├── test_results.log / test_results.xml  # Raw pytest stdout log & JUnit XML report
│   └── test_*.py / tier*.py                 # Component, protocol & adversarial unit tests
├── results/                                 # 14 ground-truth CSV/JSON tables & manifests + kaggle_runs/
│   ├── EXPERIMENT_PROVENANCE_MANIFEST.csv   # 513-row master provenance mapping commits, hashes & scripts
│   ├── MASTER_BENCHMARK_RESULTS.csv         # Canonical 16-config x 6-model x 3-seed metrics (96 rows)
│   ├── DTR_RESULTS.csv                      # Full 395-run multi-seed thermal & Arrhenius DTR metrics
│   ├── ABLATION_RESULTS.csv                 # 5-variant component ablation on ETTh1 (336, 720)
│   ├── EDGE_PROFILE.csv                     # Tesla T4 VRAM, latency, params & MACs
│   ├── WILCOXON_STATS.csv                   # Exact Wilcoxon & Holm-Bonferroni test statistics
│   ├── HPO_FAIR_COMPUTE_BENCHMARK.csv       # 5-optimizer x 40-eval fair compute benchmark
│   └── ENVIRONMENT_MANIFEST.json            # Hardware & PyTorch environment metadata
├── data/                                    # Benchmark CSVs & open transformer telemetry discovery
│   ├── ETTh1.csv, ETTh2.csv, ETTm1.csv, ETTm2.csv
│   └── discovered/                          # Utility/academic SCADA inventories, schema JSONs & Zenodo samples
├── datasets/transformers/forecast_archives/ # Harvested operational NWP weather & TSO load forecast samples
├── docs/                                    # Engineering & domain research specifications
│   ├── SECTION_C_FUTURE_FORECAST_ARCHIVES.md
│   ├── theory_formalization_report.md
│   ├── SUPPLEMENTARY_MATERIAL.docx
│   └── ncaa_research/
├── latex/                                   # Complete Springer Nature sn-jnl source tree & tables/*.tex
├── predictions/                             # 144 NPZ tensors (48 Master + 80 Baseline Seed-2024 + 16 GT)
├── figures/                                 # 6 publication figures at 600 DPI (fig1..fig6.png)
├── kaggle_export/                           # Dual-GPU Kaggle runner & archive
├── KAGGLE_NCAA_OPTION_A_SUPPLEMENT.py       # Self-contained Option A benchmark, ablation, CLPSO & edge runner
├── baseline_models.py                       # Canonical baseline wrappers used by test/benchmark harnesses
├── generate_ncaa_figures.py                 # Generates all 6 publication figures at 600 DPI from CSV/NPZ
├── ingest_kaggle_results.py                 # Zip-Slip-safe ingestor & LaTeX table synchronizer (--verify_only)
├── update_paper_markdown.py                 # Synchronizes Markdown tables from results/*.csv
├── generate_paper_v91_docx.py               # Builds paper_v91_FINAL.docx
├── build_submission_docs.py                 # Builds COVER_LETTER_NCAA.docx and DECLARATIONS_NCAA.docx
├── verify_latex_package.py                  # LaTeX, BibTeX (76/76), DPI, DOCX & stale-token auditor
├── verify_complete_submission_package.py    # 15-check complete NCAA submission package verifier
├── verify_submission_docx.py                # 12-check Word DOCX structural & metadata verifier
├── paper_ncaa.tex / sn-bibliography.bib     # Root Springer Nature manuscript source & 76-entry BibTeX
├── nomenclature_theory.tex                  # Standalone Master Nomenclature & theory LaTeX tables
├── paper_v91_FINAL.md / .docx               # Synchronized Markdown & Word manuscript
├── COVER_LETTER_NCAA.md / .docx / .pdf      # NCAA cover letter
├── DECLARATIONS_NCAA.md / .docx / .pdf      # NCAA standalone declarations
├── AUDIT_RESPONSE_REPORT.md                 # Point-by-point audit remediation report
├── EXPERIMENT_PROVENANCE_MANIFEST.md        # Human-readable guide to all 3 experimental scopes
├── DIAGNOSTIC_DEFICIT_ANALYSIS.md           # Physical & mathematical inductive-bias deficit analysis
├── TEST_READY.md / TEST_INFRA.md            # E2E test suite specification & 36-feature coverage matrix
├── PROJECT.md                               # Feature inventory (F01-F36), milestones & module contracts
├── LITERATURE_DEEP_RESEARCH_DISSECTION.md   # Deep literature synthesis across 12 exemplar papers
├── REPRODUCIBILITY.md                       # Environment, splits & deterministic reproduction guide
├── SUBMISSION_CHECKLIST.md                  # NCAA Editorial Manager upload & QA checklist
├── ZENODO_RELEASE_GUIDE.md                  # GitHub release & Zenodo DOI archival guide
├── requirements.txt / requirements-canonical.txt / requirements-publication.txt
├── pytest.ini
├── LICENSE
└── THIRD_PARTY_NOTICES.md
```

---

## Quick Verification & Reproducibility

### 1. Environment Setup
```bash
git clone https://github.com/nphu211206/KAN-PSO-Transformer-Forecasting.git
cd KAN-PSO-Transformer-Forecasting
pip install -r requirements.txt
```

### 2. Run Full Automated Verification & E2E Test Suites (CPU, Seconds)
```bash
# 1. Verify schema completeness across results/ and 144 NPZ prediction tensors
python ingest_kaggle_results.py --verify_only

# 2. Verify LaTeX balance, 76/76 bijective BibTeX citations, 600 DPI figures, DOCX & stale-token audit
python verify_latex_package.py

# 3. Verify complete NCAA submission package & Word DOCX structural integrity
python verify_complete_submission_package.py
python verify_submission_docx.py

# 4. Run full 365-test 4-tier E2E verification suite (Tier 1..4)
python tests/e2e/run_e2e_tests.py --fast

# 5. Verify 144-NPZ Bessel ddof=1 / Wilcoxon-Holm benchmarks & operational forecast archive causality
pytest tests/test_challenger_m6_benchmarks.py tests/test_forecast_archives.py -v
```

### 3. Regenerate All 6 Figures & Synchronized Documents
```bash
python generate_ncaa_figures.py
python update_paper_markdown.py
python generate_paper_v91_docx.py
python build_submission_docs.py
```

### 4. Re-Run Full Experiments (Dual-GPU T4 / Single GPU)
```bash
# Quick smoke verification (~2 mins)
python KAGGLE_NCAA_OPTION_A_SUPPLEMENT.py --mode SMOKE_TEST --data_dir ./data

# Full Option A 4-Suite Benchmark, Ablation, CLPSO Trace & Edge Profiling (~60-90 mins on T4x2)
python KAGGLE_NCAA_OPTION_A_SUPPLEMENT.py --mode FULL_OPTION_A --data_dir ./data
```

---

## Data Availability & Citation

- **Benchmark Datasets:** Public ETT datasets (`ETTh1.csv`, `ETTh2.csv`, `ETTm1.csv`, `ETTm2.csv`) included in [`data/`](data/) from [zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset). Operational forecast archive samples and SCADA discovery reports reside in [`datasets/transformers/forecast_archives/`](datasets/transformers/forecast_archives/) and [`data/discovered/`](data/discovered/).
- **Archival DOI:** `https://doi.org/10.5281/zenodo.24200012` (see [ZENODO_RELEASE_GUIDE.md](ZENODO_RELEASE_GUIDE.md)).

```bibtex
@article{nguyen2026psotcwavkan,
  title={PSO-TCWavKAN: Swarm-Optimized Temporal Continuous Wavelet Kolmogorov--Arnold Networks for Power Transformer Thermal Dynamics Forecasting},
  author={Nguyen, Phu Toan},
  journal={Neural Computing and Applications (Submitted)},
  year={2026},
  note={Code and archive: https://github.com/nphu211206/KAN-PSO-Transformer-Forecasting}
}
```
