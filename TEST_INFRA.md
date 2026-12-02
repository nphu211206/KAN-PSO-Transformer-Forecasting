# E2E Test Infra: PSO-TCWavKAN Research Mission

## Test Philosophy
- **Opaque-Box & Requirement-Driven**: Tests are designed strictly from user research charter requirements, IEEE Std C57.91 thermal dynamics, Springer Nature `sn-jnl.cls` publication rules, and `PROJECT.md § Feature Inventory` (F01–F36), rather than internal private module implementations.
- **Methodology**: Systematic 4-tier methodology:
  1. *Category-Partition Testing* (Tier 1: Feature Coverage on equivalence classes, ≥5 tests per feature).
  2. *Boundary Value Analysis & Stress Testing* (Tier 2: Boundary & Corner Cases, E01–E12 edge cases, extreme scales/lookbacks).
  3. *Pairwise Combinatorial Testing* (Tier 3: Cross-Feature Interactions, shared state/data flow).
  4. *Real-World Workload Testing* (Tier 4: Acceptance Scenarios, ETTh1/ETTh2/ETTm1/ETTm2 datasets, end-to-end industrial DTR alert & Arrhenius aging pipelines).

---

## Feature Inventory & Multi-Tier Matrix

Every feature from F01 to F36 is accounted for with minimum required coverage thresholds:

| # | Feature | Milestone | Description | Tier 1 (Req ≥5) | Tier 2 | Tier 3 | Tier 4 |
|---|---------|-----------|-------------|:---------------:|:------:|:------:|:------:|
| F01 | RevIN Normalization | M1 | Affine scaling ($\gamma, \beta$) & stabilized denominator | 5 | ✓ | ✓ | ✓ |
| F02 | Target-Channel Denorm | M1 | Slices and inverts instance norm for target channel (OT) | 5 | ✓ | ✓ | ✓ |
| F03 | MKSD Series Decomp | M1 | Moving-average kernels ($k \in \{25, 49\}$) with zero-mean seasonal | 5 | ✓ | ✓ | ✓ |
| F04 | Linear Trend Projection | M1 | Direct linear projection mapping trend across lookback $L \to H$ | 5 | ✓ | ✓ | ✓ |
| F05 | Linear Seasonal Projection | M1 | Linear baseline mapping seasonal across lookback $L \to H$ | 5 | ✓ | ✓ | ✓ |
| F06 | Temporal Patch Embedding | M1 | 1D unfolding with patch length $P$, stride $S$, latent dimension $D$ | 5 | ✓ | ✓ | ✓ |
| F07 | Pre-LN TC-WavKAN Blocks | M1 | Residual blocks with Pre-LN, local depthwise conv, wavelet bank | 5 | ✓ | ✓ | ✓ |
| F08 | Local 1D Depthwise Conv | M1 | Depthwise conv (kernel 5, groups=$D$) mixing adjacent patches | 5 | ✓ | ✓ | ✓ |
| F09 | Continuous Wavelet Bank | M1 | Dyadic filter bank evaluating Morlet, MexHat, DoG bases | 5 | ✓ | ✓ | ✓ |
| F10 | $C^\infty$ Smooth Bounding | M1 | Coordinate mapping $z_{\text{smooth}} = 5.0 \tanh(z / 5.0)$ | 5 | ✓ | ✓ | ✓ |
| F11 | Dynamic Positional Mixing | M1 | Patch positional embedding + MLP modulation per patch | 5 | ✓ | ✓ | ✓ |
| F12 | DropKAN Regularization | M1 | Stochastic zeroing of wavelet basis activation edges ($p \in [0, 0.2]$) | 5 | ✓ | ✓ | ✓ |
| F13 | $O(D \cdot N)$ Token Mixing | M1 | Multi-scale depthwise 1D conv replacing quadratic attention | 5 | ✓ | ✓ | ✓ |
| F14 | Cross-Channel Mixer | M1 | Inter-feature interaction across load covariates and OT | 5 | ✓ | ✓ | ✓ |
| F15 | Adaptive Dual FFT Head | M1 | Dual-branch seasonal predictor (pooling + RFFT shrinkage) | 5 | ✓ | ✓ | ✓ |
| F16 | Neural Router Gating | M1 | Instance-dependent gating $g(x) \in (0, 1)$ blending linear & WavKAN | 5 | ✓ | ✓ | ✓ |
| F17 | Proposition 1 Recovery | M1 | Asymptotic linear collapse to MultiKernelDLinear as $g(x) \to 0$ | 5 | ✓ | ✓ | ✓ |
| F18 | Canonical CLPSO Swarm | M2 | Maurice Clerc factor ($\chi \approx 0.7298$), single-exemplar velocity | 5 | ✓ | ✓ | ✓ |
| F19 | Swarm Diversity $S(t)$ | M2 | Normalized Euclidean dispersion across hyper-diagonal | 5 | ✓ | ✓ | ✓ |
| F20 | Bilevel Surrogate HPO | M2 | Decoupled $\theta$ and $W$ optimization with zero test leakage | 5 | ✓ | ✓ | ✓ |
| F21 | Bijective 7D Search Space | M2 | Mapping between $[0, 1]^7$ and mixed discrete/continuous $\theta$ | 5 | ✓ | ✓ | ✓ |
| F22 | IEEE C57.91 Thermal ODE | M4 | First-order oil thermal inertia differential equation | 5 | ✓ | ✓ | ✓ |
| F23 | Winding Hot-Spot (HST) | M4 | IEEE standard calculation $\Theta_{\text{HST}} = \Theta_{\text{OT}} + 28.0 \cdot K^{1.6}$ | 5 | ✓ | ✓ | ✓ |
| F24 | Arrhenius Aging Rate | M4 | Exponential thermal insulation life degradation factor | 5 | ✓ | ✓ | ✓ |
| F25 | DTR Alert Assessment | M4 | Binary alerts ($>90^{\circ}\text{C}$ OT, $>110^{\circ}\text{C}$ HST), F1, lead time | 5 | ✓ | ✓ | ✓ |
| F26 | Chronological Partitioning | M3 | 12/4/4 month train/val/test splits with scaler fit on train | 5 | ✓ | ✓ | ✓ |
| F27 | S / MS / M Standardization | M3 | Univariate ($S$), Multivariate-to-Univ ($MS$), Multivariate ($M$) | 5 | ✓ | ✓ | ✓ |
| F28 | 5-Seed Randomization | M3 | Bitwise reproducibility across seeds $[2024, 2025, 2026, 2027, 2028]$ | 5 | ✓ | ✓ | ✓ |
| F29 | Hypothesis Testing Suite | M5 | Wilcoxon, Diebold-Mariano HAC, Friedman, Nemenyi CD tests | 5 | ✓ | ✓ | ✓ |
| F30 | Baseline Model Registry | M3 | NLinear, DLinear, PatchTST, iTransformer, ModernTCN, TimeKAN | 5 | ✓ | ✓ | ✓ |
| F31 | Complexity Profiler | M5 | FLOPs, parameters, static memory, peak VRAM, and latency | 5 | ✓ | ✓ | ✓ |
| F32 | LaTeX NCAA Generator | M5 | Complete Springer Nature `sn-jnl.cls` submission package | 5 | ✓ | ✓ | ✓ |
| F33 | Cover Letter & Ethics | M5 | Single-author first-person letter, ethics & AI disclosures | 5 | ✓ | ✓ | ✓ |
| F34 | Multi-Tier E2E Runner | E2E | 4-tier test runner (`run_e2e_tests.py`), reporting & JSON metrics | 5 | ✓ | ✓ | ✓ |
| F35 | Risk & Track Decision | M3 | Data Gate 0 evaluation (Track B Multirate vs Track D Diagnostic) | 5 | ✓ | ✓ | ✓ |
| F36 | Prior-Art Novelty Audit | M3 | Overlap scoring vs Wav-KAN, TimeKAN, WaveKAN, MoEKAN | 5 | ✓ | ✓ | ✓ |

**Total Tier 1 Target**: ≥ 180 tests ($36 \times 5$).  

---

## Test Architecture

### Directory Layout
```
tests/
├── e2e/
│   ├── conftest.py                            # Shared fixtures (model factory, synthetic datasets, seeding)
│   ├── run_e2e_tests.py                       # Unified 4-tier E2E test runner CLI
│   ├── e2e_summary.json                       # Autogenerated test execution report
│   ├── tier1_feature_coverage/                # Tier 1: Category-partition feature tests (F01–F36)
│   │   ├── test_f01_to_f05_linear_revin.py
│   │   ├── test_f06_to_f10_wavelet_blocks.py
│   │   ├── test_f11_to_f17_routing_prop1.py
│   │   ├── test_f18_to_f21_clpso_bilevel.py
│   │   ├── test_f22_to_f25_ieee_physics.py
│   │   ├── test_f26_to_f30_data_baselines.py
│   │   └── test_f31_to_f36_stats_latex_e2e.py
│   ├── tier2_boundary_corner/                 # Tier 2: Boundary value analysis & stress tests (E01–E12)
│   │   ├── test_tier2_bva_stress.py
│   │   └── test_tier2_publication_boundaries.py
│   ├── tier3_cross_feature/                   # Tier 3: Pairwise combinatorial interactions
│   │   ├── test_tier3_architectural_interactions.py
│   │   └── test_tier3_publication_synchronization.py
│   └── tier4_real_world/                      # Tier 4: Real-world acceptance scenarios
│       ├── test_tier4_telemetry_forecasting_scenarios.py
│       └── test_tier4_publication_acceptance_scenarios.py
├── test_baselines.py                          # Baseline registry validation
├── test_canonical_clpso.py                    # Canonical CLPSO optimization mechanics
├── test_physics_loss.py                       # IEEE Std C57.91-2011 physical laws
├── test_stats_suite.py                        # Statistical hypothesis test validation
└── test_theory_proofs.py                      # Proposition 1 and Theorem 1 proofs
```

### Test Runner Specification
- **Primary Pytest Invocation**:
  ```powershell
  pytest tests/ -v
  ```
- **Unified E2E Suite Runner**:
  ```powershell
  python tests/e2e/run_e2e_tests.py --json-report tests/e2e/e2e_summary.json
  ```
- **Pass / Fail Semantics**:
  - Exit code `0`: 100% tests passed.
  - Zero tolerance for skipped or expected-to-fail tests on core criteria.
  - Strict time budget: Full suite runs in under 120 seconds on standard CPU.

---

## Boundary & Corner Case Catalog (Tier 2: E01–E12)

| # | Edge Case | Description | Expected System Behavior |
|---|-----------|-------------|--------------------------|
| E01 | Extreme Lookback ($L \in \{24, 720, 2048\}$) | Smallest and longest sequence lengths | Patch embedding scales dynamically without out-of-bounds slicing |
| E02 | Extreme Horizon ($H \in \{1, 24, 720\}$) | Single-step to long-horizon forecasting | Direct linear & dual FFT projection matrices maintain shape compatibility |
| E03 | Flatline Input ($\sigma^2 = 0$) | Constant zero or non-zero sensor input | RevIN stabilized denominator ($\sqrt{\sigma^2 + \epsilon}$) avoids division by zero |
| E04 | Infinite / NaN Noise | Inf or NaN injected into load telemetry | Numerical assertion triggers graceful handling or error containment |
| E05 | Scale Shift ($10^{-5}$ to $10^5$) | Extremely small or large signal amplitudes | Normalization preserves dynamic range without underflow/overflow |
| E06 | Single Channel ($C=1, S$) | Pure univariate time series | Model automatically bypasses cross-channel mixer without dimension error |
| E07 | High Dimension ($C=64$) | High-dimensional multivariate time series | $O(D \cdot N)$ inter-patch convolution scales linearly without OOM |
| E08 | Router Gate Extrema ($g(x) \in \{0.0, 1.0\}$) | Deterministic gating collapse | Exactly recovers MultiKernelDLinear at $g(x) \to 0$ (Proposition 1) |
| E09 | Swarm Boundary Clamping | Particles exiting unit hypercube $[0, 1]^7$ | Coordinate reflection/clamping enforces valid hypercube bounds |
| E10 | Stagnation & Zero Diversity | All particles converge to identical point | Cauchy mutation refresh successfully restores diversity $S(t) > 0.05$ |
| E11 | Ambient Temp Extremes ($-40^{\circ}\text{C}$ to $+60^{\circ}\text{C}$) | Arctic freeze to desert heat | IEEE thermal ODE produces stable positive top-oil temperature rise |
| E12 | Transformer Emergency Overload ($K = 2.5$) | Massive overload current | Hot-spot temperature correctly triggers immediate DTR alert with F1=1.0 |

---

## Real-World Application Scenarios (Tier 4)

| # | Scenario | Features Exercised | Complexity | Description |
|---|----------|--------------------|:----------:|-------------|
| S01 | ETTh1 Long-Horizon OT Benchmark | F01, F03, F06–F17, F26, F27 | High | 96 $\to$ 96/192/336/720 hourly forecasting on ETTh1 electricity transformer |
| S02 | ETTh2 Multivariate Benchmark | F01–F17, F26, F27 | High | Full 7-variable coupled forecasting on ETTh2 under load shifts |
| S03 | ETTm1 Sub-Hourly 15-Minute Forecasting | F01, F03, F06, F13, F26 | High | High-frequency 15-minute grid monitoring with lookback 384 |
| S04 | ETTm2 Sub-Hourly 15-Minute Forecasting | F01, F03, F06, F13, F26 | High | High-frequency 15-minute grid monitoring with lookback 384 |
| S05 | Grid Transformer Heatwave & Overload | F22, F23, F24, F25 | High | Extreme summer heatwave ($45^{\circ}\text{C}$) + 150% peak load; validates DTR alerts |
| S06 | End-to-End Industrial DTR Pipeline | F01–F17, F22–F25 | Critical | Raw telemetry $\to$ PSOTCWavKAN $\to$ Top-Oil $\to$ Hot-Spot $\to$ Arrhenius Aging $\to$ DTR Alert F1 |
| S07 | Full Publication Consistency & Audit | F28, F29, F31–F33 | High | LaTeX compilation verification, 300 DPI figure check, Wilcoxon test integrity |

---

## Coverage Thresholds & Completion Criteria

1. **Tier 1 (Feature Coverage)**:
   - Minimum **5 tests** per feature across all 36 features (**≥180 tests total**).
2. **Tier 2 (Boundary & Corner Cases)**:
   - All 12 boundary categories E01–E12 covered with minimum **≥100 tests total**.
3. **Tier 3 (Cross-Feature Combinations)**:
   - Minimum **≥30 pairwise interaction tests**.
4. **Tier 4 (Real-World Acceptance Scenarios)**:
   - Minimum **≥15 realistic multi-dataset and industrial scenarios** (including ETTh1, ETTh2, ETTm1, ETTm2, DTR pipeline).
5. **Quality & Pass Rate**:
   - **100% test pass rate** (0 failures, 0 errors) across the entire test suite.
   - Clean Forensic Audit with ZERO integrity violations.
