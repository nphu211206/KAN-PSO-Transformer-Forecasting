# External Third-Party Archives & Raw Dumps Note

To keep this public release repository lightweight, license-compliant, and free of large third-party binary archives (>= 5 MB or external raw dumps), the following upstream items referenced during data scouting (`ACADEMIC_REPOSITORIES_INVENTORY.md`, `REPO_CRAWLER_REPORT.md`) are **not** bundled here and should be fetched directly from their canonical sources if needed:

| Omitted Local Artifact | Upstream Source / DOI | Reason Omitted |
| :--- | :--- | :--- |
| `zenodo_hits/6830724_DTR-v1.0.1.zip` (49.56 MB) | Zenodo `10.5281/zenodo.6830724` | Large third-party archive (>= 45 MB) |
| `zenodo_hits/22904790_transformer-telemetry-integrity-audit-v0.1.0.zip` (0.86 MB) | Zenodo `10.5281/zenodo.22904790` | External raw archive dump (findings summarized in `ACADEMIC_REPOSITORIES_INVENTORY.md`) |
| `ieee_50mva/` (`*.tif` ~7.3–7.6 MB each, `*.pdf`, `*.fig`, `*.xlsx`) | IEEE DataPort `10.21227/b9qq-nq89` | Large third-party TIFs (>= 5 MB) & CIGRE/WEG raw test binaries |
| `zenodo_12509818/` (`*.m`, `*.mat`) | Zenodo `10.5281/zenodo.12509818` | External third-party MATLAB simulation dump (synthetic IEC 60076-7, failed Criterion A) |
| `zenodo_23654093/` (`*.py`, `*.csv`, `*.png`) | Zenodo `10.5281/zenodo.23654093` | External third-party FBG simulation dump (48h synthetic IEEE C57.91, failed Criterion A/C) |
| `zenodo_papers/` (`isgt_top_oil_anomaly.pdf`, `segan_grey_box.pdf`, `.txt`) | Published academic papers | Third-party copyrighted PDFs |
| `*.html` (`mendeley_98f4z3f8tx_page.html`, `sample_dataport_page.html`, `single_phase_temp_page.html`) | Public web pages | Raw scraped HTML snapshots |

## Retained Open-Access Research Samples & Metadata
- `ACADEMIC_REPOSITORIES_INVENTORY.md`, `REPO_CRAWLER_REPORT.md`: Scouting synthesis reports.
- `*.json`: Crawled repository metadata and schema inspections (`schema_inspection.json`, `zenodo_*.json`, etc.).
- `sample_*.csv`: 500-row sample slices from `ETTh1` and `devkakeri06/TransfomerFaultPrediction`.
- `zenodo_hits/*.csv` & `zenodo_hits/17223516_README.txt`: Open-access Zenodo CSV datasets (< 4 MB each), preserving SINTEF Energi AS CC-BY 4.0 attribution for record `17223516`.
