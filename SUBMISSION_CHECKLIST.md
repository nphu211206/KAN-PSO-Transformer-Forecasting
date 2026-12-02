# Neural Computing and Applications (NCAA) Submission Checklist

**Manuscript:** *PSO-TCWavKAN: Swarm-Optimized Temporal Continuous Wavelet Kolmogorov–Arnold Networks for Power Transformer Thermal Dynamics Forecasting*  
**Venue:** *Neural Computing and Applications* (Springer Nature, ISSN 0941-0643 / 1433-3058)  
**Publication Route:** Traditional Subscription Model (**0-APC Free Publishing**)  
**Author:** Phu Toan Nguyen (`nphu211206@gmail.com`, ORCID: `0009-0005-0529-2131`)

---

## Editorial Manager Upload Files

### Route A — Recommended (LaTeX Source Submission)
- `paper_ncaa.tex` (Document class `\documentclass[pdflatex,sn-mathphys-num,referee,lineno]{sn-jnl}`, balanced braces/environments, zero `\bibliographystyle`; mirrored identically in `latex/paper_ncaa.tex` alongside `latex/sn-jnl.cls`, `latex/sn-mathphys-num.bst`, `latex/nomenclature_theory.tex`, and `latex/tables/*.tex`)
- `sn-bibliography.bib` (76 verified BibTeX keys, 100% bijective with `\cite{}` calls, clean DOIs)
- Figures at >= 600 DPI:
  - `figures/fig1_architecture.png`
  - `figures/fig2_wavelet_basis.png`
  - `figures/fig3_forecast_curves.png`
  - `figures/fig4_residual_boxplots.png`
  - `figures/fig5_pso_convergence.png`
  - `figures/fig6_benchmark_comparison.png`
  > **Important Editorial Manager Note:** `paper_ncaa.tex` configures `\graphicspath{{figures/}{./}}` and references bare filenames (`fig1_architecture.png`–`fig6_benchmark_comparison.png`), so both hierarchical Overleaf ZIP compilation (`figures/` subfolder) and flattened single-directory Editorial Manager uploads build identically without manual path edits.
- `COVER_LETTER_NCAA.docx` / `COVER_LETTER_NCAA.pdf` (2 balanced pages, first-person singular, clean typography)
- `DECLARATIONS_NCAA.docx` / `DECLARATIONS_NCAA.pdf` (1 page, all mandatory Springer Nature sections)

### Route B — Word Manuscript Backup (Optional / If Requested)
- `paper_v91_FINAL.docx` (26 pages rendered via LibreOffice, 11.44 MB, continuous line numbering, running header/footer, booktabs tables, embedded 600 DPI figures)

---

## Pre-Submission Technical Audit Status

- [x] **100% Real Kaggle Ground Truth & 513-Row Provenance Manifest:** 395-run multi-seed suite (Tables 1–2, `results/DTR_RESULTS.csv`), 16-config canonical suite (96 rows, 144 NPZs, `ddof=1`), 4-variant ablation, CLPSO convergence/sensitivity & fair-compute HPO logs, Tesla T4 edge profile (`PyTorch 2.11.0+cu130`), and `results/EXPERIMENT_PROVENANCE_MANIFEST.csv` (`AUDIT_RESPONSE_REPORT.md`).
- [x] **LaTeX, BibTeX & Submission Package Hygiene:** `ingest_kaggle_results.py --verify_only`, `verify_latex_package.py` (`0 errors`, `76/76` bijective keys), `verify_complete_submission_package.py` (`15/15`), and `verify_submission_docx.py` (`12/12`) pass.
- [x] **Automated Statistical, Tensor & 365-Test E2E Suite:** `tests/e2e/run_e2e_tests.py --fast` (`365/365` passed across Tiers 1–4; `tests/e2e/e2e_summary.json`, `tests/test_results.log`, `tests/test_results.xml`) and `pytest tests/test_challenger_m6_benchmarks.py tests/test_forecast_archives.py -v` (`7/7` + `7/7` passed).
- [x] **Visual & Document QA:** All 6 figures (600 DPI) and rendered PDF pages of `paper_v91_FINAL.docx` (26 pages), `COVER_LETTER_NCAA.docx` / `.pdf` (2 pages), and `DECLARATIONS_NCAA.docx` / `.pdf` (1 page) verified for zero text clipping, overlaps, orphan signatures, or unconverted LaTeX tokens.
- [x] **GitHub Release Synchronization (`github_release/`):** Full modular packages (`models/`, `optim/`, `pipeline/`, `scripts/`), 365-test suite (`tests/`), LaTeX sources (`latex/`), audit/provenance reports, operational forecast archives (`datasets/transformers/forecast_archives/`), and SCADA discovery archive (`data/discovered/`) staged and verified with zero `clamp(-5` contradictions, zero secrets, and all files within GitHub size limits.
- [ ] **GitHub Push & Zenodo Release Tag (`v1.0.0`):** Commit and push `github_release/` to `https://github.com/nphu211206/KAN-PSO-Transformer-Forecasting.git` (`main`) and verify live Zenodo DOI archival (`10.5281/zenodo.24200012`).
- [ ] **Overleaf Compile Check:** Quick compile check inside Springer Nature `sn-jnl` template prior to final Editorial Manager PDF sign-off.
