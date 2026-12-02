# Reproducibility Guide — PSO-TCWavKAN (NCAA Submission Package)

This repository provides a complete, deterministic, leak-free reproduction package for:

> **PSO-TCWavKAN: Swarm-Optimized Temporal Continuous Wavelet Kolmogorov–Arnold Networks for Power Transformer Thermal Dynamics Forecasting**  
> Phu Toan Nguyen (ORCID: [0009-0005-0529-2131](https://orcid.org/0009-0005-0529-2131)), *Neural Computing and Applications* (Submission)

---

## 1. Execution Environment

Verified experimental configuration (recorded in [`results/ENVIRONMENT_MANIFEST.json`](results/ENVIRONMENT_MANIFEST.json)):
- **Hardware:** 2 × NVIDIA Tesla T4 (Dual-GPU coordinator shard execution)
- **Python:** `3.13.16` (`PyTorch 2.11.0+cu130`)
- **Total Wall-Clock Runtime (`FULL_OPTION_A`):** `9,124.03 s` (Shard 0: `7,737.58 s`; Shard 1: `9,122.56 s`)

Dependency manifests:
- `requirements.txt` — local verification, testing, figure generation, and DOCX auditing
- `requirements-canonical.txt` — Kaggle canonical experiment environment (`torch==2.10.0+cu128`, `transformers==5.0.0`)
- `requirements-publication.txt` — post-experiment figure rendering and DOCX validation

Install local verification and testing dependencies:
```bash
pip install -r requirements.txt
```

---

## 2. Canonical Data Split, Leak-Free Protocol & Experimental Scopes

- **Dataset:** Public Electricity Transformer Temperature (`ETTh1.csv`, `ETTh2.csv`, `ETTm1.csv`, `ETTm2.csv` included in `data/`, sourced from [zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset)). Primary benchmark evaluation strictly targets univariate Top-Oil Temperature (`OT`, $C=1$).
- **12/4/4-Month Canonical Window Split:**
  - `train`: `[0, 8640)`
  - `val`: `[8640 - L, 11520)`
  - `test`: `[11520 - L, 14400)`
- **Standardization:** `StandardScaler` fit strictly on `[0, 8640)` (`ETTh1`: $\mu = 17.1283^\circ\mathrm{C}, \sigma = 9.1765^\circ\mathrm{C}$; `ETTh2`: $\mu = 26.8720^\circ\mathrm{C}, \sigma = 11.5847^\circ\mathrm{C}$).
- **Leak-Free CLPSO Surrogate:** 15% subsample strictly inside `[0, 8640)`, partitioned 85%/15% into disjoint surrogate train/validation windows with separation buffer $\Delta = L + H - 1$. Zero validation or test leakage occurs during swarm optimization.
  - Note on search spaces (see [`AUDIT_RESPONSE_REPORT.md`](AUDIT_RESPONSE_REPORT.md)): the benchmark runner pre-optimizes the continuous 4D tuple $(\omega_0, \log s, \log\alpha, \log_{10}\eta)$, while `optim/bilevel_optimizer.py` implements the 7D structural search space $(k_1, k_2, K, p_{\mathrm{drop}}, \lambda_{\mathrm{phys}}, \eta, \mathrm{wd})$.
- **Seeds & Variance Convention:** 5 seeds `{2024, 2025, 2026, 2027, 2028}` for the comprehensive 395-run multi-seed suite (Tables 1–2, Table 3 Panel A); 3 seeds `{2024, 2025, 2026}` for the canonical 16-configuration suite (`MASTER_BENCHMARK_RESULTS.csv`, Table 3 Panel B, Table 4). All standard deviations use Bessel's correction (`ddof=1`).
- **Provenance Mapping:** Every reported metric across all three experimental scopes (395-run multi-seed suite, 16-config lookback suite, and ablation/HPO/edge suites) is traced to exact Git commit SHA, dataset SHA256, split boundaries, and artifact paths in [`results/EXPERIMENT_PROVENANCE_MANIFEST.csv`](results/EXPERIMENT_PROVENANCE_MANIFEST.csv) (513 rows) and [`EXPERIMENT_PROVENANCE_MANIFEST.md`](EXPERIMENT_PROVENANCE_MANIFEST.md).
- **Operational Forecast & Open SCADA Archives:** Leak-free operational NWP weather and TSO load forecast archive samples reside in `datasets/transformers/forecast_archives/` (methodology in `docs/SECTION_C_FUTURE_FORECAST_ARCHIVES.md`, engine in `scripts/forecast_archives/`), and public transformer SCADA repository discoveries are cataloged in `data/discovered/`.

---

## 3. Verification Without GPU Re-Training (Seconds)

All `144` NPZ arrays (`16` ground-truth `trues`, `48` Master 3-seed `preds`, `80` baseline Seed-2024 `preds`) and `14` CSV/JSON result/manifest files in `results/` (plus `results/kaggle_runs/`) are included directly in this release.

```bash
# 1. Verify schema completeness across results/ and predictions/ (144 NPZs)
python ingest_kaggle_results.py --verify_only

# 2. Verify LaTeX balance, 76/76 bijective BibTeX citations, 600 DPI figures, DOCX & stale-token sweep
python verify_latex_package.py

# 3. Verify complete NCAA submission package (15 checks) and Word DOCX structure (12 checks)
python verify_complete_submission_package.py
python verify_submission_docx.py

# 4. Run full 365-test 4-tier E2E verification suite (Tier 1..4)
python tests/e2e/run_e2e_tests.py --fast --json-report tests/e2e/e2e_summary.json

# 5. Verify Bessel ddof=1 stats, 144 NPZs, exact Wilcoxon-Holm tests & forecast archive causality
pytest tests/test_challenger_m6_benchmarks.py tests/test_forecast_archives.py -v

# 6. Regenerate all 6 600-DPI figures and synchronize Word / Markdown manuscripts
python generate_ncaa_figures.py
python update_paper_markdown.py
python generate_paper_v91_docx.py
python build_submission_docs.py
```

---

## 4. Full From-Scratch Benchmark Execution (GPU)

The Option A 4-suite empirical runner lives in [`KAGGLE_NCAA_OPTION_A_SUPPLEMENT.py`](KAGGLE_NCAA_OPTION_A_SUPPLEMENT.py), alongside modular benchmarking scripts in `scripts/` and `kaggle_export/runner_dual_gpu.py`.

```bash
# Full dual-GPU (or single-GPU fallback) reproduction using included data/:
python KAGGLE_NCAA_OPTION_A_SUPPLEMENT.py --mode FULL_OPTION_A --data_dir ./data
```

| Suite | Scope | Key Output Files |
| :--- | :--- | :--- |
| **Suite 1** | 16 configs × 6 models × 3 seeds + CLPSO hyperparameters + 144 NPZs | `results/MASTER_BENCHMARK_RESULTS.csv`, `results/CLPSO_PER_CONFIG_LOG.csv`, `predictions/*.npz` |
| **Suite 2** | 5-variant ablation (`full`, `no_revin`, `no_tcd`, `spline_kan_block`, `no_clpso`) on `ETTh1 (336, 720)` × 3 seeds | `results/ABLATION_RESULTS.csv` |
| **Suite 3** | Convergence trace (`CLPSO seeds 42,43,44` vs `Std PSO` & `LDW-PSO`, $G=10$) & swarm sensitivity ($S \in \{5,10,20,40\}$) + 5-optimizer HPO | `results/CLPSO_CONVERGENCE_LOG.csv`, `results/CLPSO_SENSITIVITY_LOG.csv`, `results/HPO_FAIR_COMPUTE_BENCHMARK.csv` |
| **Suite 4** | Synchronized Tesla T4 VRAM/latency profiling ($B=1$), two-sided exact Wilcoxon + Holm tests, env manifest | `results/EDGE_PROFILE.csv`, `results/WILCOXON_STATS.csv`, `results/ENVIRONMENT_MANIFEST.json` |
