# PSO-TCWavKAN Master Experiment Provenance Manifest

**Git Commit SHA**: `1129a2dc3747b5b95b69380a12bde636d0679513`  
**ETTh1 Dataset SHA256**: `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066`  
**ETTh2 Dataset SHA256**: `a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b`  
**Total Tracked Result Records**: 513  

## 1. Experimental Universe Mapping

To completely resolve peer-review provenance ambiguity across development stages:

| Suite Identifier | Target Scope | Models | Seeds | Configurations | Primary Manuscript Tables |
|:---|:---|:---:|:---:|:---:|:---|
| **Full Multi-Seed Evaluation Suite** | Comprehensive 395-run suite | 11 | 5 ([2024..2028]) | 8 (L=336, H in {96,192,336,720}) | Table 1 (ETTh1), Table 2 (ETTh2), Table 3 Panel A, Table 4 (Physics DTR) |
| **Canonical 16-Config Benchmark** | Lookback sensitivity (L in {96, 336}) | 6 | 3 ([2024..2026]) | 16 (L in {96,336}, H in {96..720}) | Table 3 Panel B, MASTER_BENCHMARK_RESULTS.csv |
| **Component Ablation Suite** | Structural variant isolation | 5 | 3 ([2024..2026]) | 1 (ETTh1, L=336, H=720) | Table 4 (Ablation), ABLATION_RESULTS.csv |
| **Fair Compute HPO Benchmark** | Continuous vs Evolutionary Tuners | 5 | 1 (Seed 42) | 1 (Surrogate Proxy, budget=40) | Figure 5, HPO_FAIR_COMPUTE_BENCHMARK.csv |
| **Edge Hardware Profiling** | NVIDIA Tesla T4 Edge Viability | 6 | 1 (Seed 2024) | 2 ((96,96) and (336,720)) | Table 5 (Edge Profile), EDGE_PROFILE.csv |

## 2. Table-to-Artifact Mapping

- **Table 1 (`table1_etth1.tex`)**: 11 models x 4 horizons on ETTh1 ($L=336$) over 5 seeds. Data: `DTR_RESULTS.csv` / `MASTER_BENCHMARK_RESULTS.csv`.
- **Table 2 (`table2_etth2.tex`)**: 11 models x 4 horizons on ETTh2 ($L=336$) over 5 seeds. Data: `DTR_RESULTS.csv` / `MASTER_BENCHMARK_RESULTS.csv`.
- **Table 3 (`table3_hypothesis.tex`)**: Paired Wilcoxon signed-rank test and step-down Holm-Bonferroni correction. Panel A: 395-run suite ($N \le 40$). Panel B: 16-configuration suite ($N=16$). Data: `WILCOXON_STATS.csv`.
- **Table 4 (`table4_ablation.tex`)**: 5 variants isolating RevIN, TCD, Wavelet vs B-Spline, and CLPSO. Data: `ABLATION_RESULTS.csv`.
- **Table 5 (`table5_edge.tex`)**: Latency, VRAM, and MAC accounting on Tesla T4. Data: `EDGE_PROFILE.csv`.
- **Table 6 (`table6_taxonomy.tex`)**: Structural taxonomy of LTSF paradigms.

## 3. Physical DTR & Thermal Alert Clarification

1. **Absence of Emergency Over-Temperature Events**: In the historical ETT substation telemetry, top-oil temperature never reaches $90^\circ\text{C}$ (peak operating temperature $\le 45^\circ\text{C}$). Hence, standard emergency alert metrics (F1) register $0.000$ due to $N_{\text{breach}} = 0$, not model defect.
2. **Identical Continuous OT and HST Error**: Under IEEE Std C57.91-2011, $\Theta_{\text{HST}} = \Theta_{\text{OT}} + 28.0 \cdot K^{1.6}$. When evaluated against identical load ratio $K$, the offset cancels out: $\hat{\Theta}_{\text{HST}} - \Theta_{\text{HST}} \equiv \hat{\Theta}_{\text{OT}} - \Theta_{\text{OT}}$, so continuous MAE/RMSE is mathematically identical. However, non-linear Arrhenius insulation degradation $V = \exp[15000/383.15 - 15000/(\Theta_{\text{HST}}+273.15)]$ compounds thermal forecast errors into significant aging MAPE differences (33.7% to 120.4%).
