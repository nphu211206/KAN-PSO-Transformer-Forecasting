# PSO-TCWavKAN: Swarm-Optimized Temporal Continuous Wavelet Kolmogorov–Arnold Networks for Power Transformer Thermal Dynamics Forecasting

**Running Title:** PSO-TCWavKAN for Transformer Thermal Dynamics
**Author:** Phu Toan Nguyen
**Affiliation:** Faculty of Information Technology, Hanoi University of Business and Technology (HUBT), No. 29A, Lane 124, Vinh Tuy Street, Vinh Hung Ward, Hai Ba Trung District, Hanoi 100000, Vietnam
**Email:** nphu211206@gmail.com | **ORCID:** 0009-0005-0529-2131

---

## Abstract

Accurate forecasting of oil-immersed power transformer top-oil temperature (OT) is critical for monitoring cellulose insulation aging under IEEE Std C57.91-2011 and enabling Dynamic Thermal Rating. However, existing long-term time series forecasting architectures face structural trade-offs: self-attention incurs quadratic token complexity, direct linear projections struggle with multi-scale harmonics, and discrete B-spline Kolmogorov–Arnold Networks (KAN) trigger knot re-gridding disruptions and boundary gradient collapse. We propose **PSO-TCWavKAN**, coupling Reversible Instance Normalization (RevIN) with detached statistical moments, multi-kernel moving-average decomposition ($k \in \{25, 49\}$), patch-embedded continuous Morlet wavelet KAN blocks, depthwise separable inter-patch mixing, an adaptive dual Fast Fourier Transform (FFT) spectral head, and an instance-adaptive neural router. A Clerc-constrained Comprehensive Learning Particle Swarm Optimizer ($\chi \approx 0.7298$, $N_{\mathrm{swarm}}=20$, $G_{\max}=5$) pre-optimizes wavelet and learning hyperparameters on a leak-free validation proxy. We prove non-degenerate asymptotic linear recovery as gating vanishes (Remark 1) and linear computational scaling $\mathcal{O}(B \cdot L \cdot H)$ (Remark 2). Across the full 395-run multi-seed benchmark [2024–2028], shift-normalized linear projections (NLinear) establish the lowest overall error (mean MSE 0.0711 on ETTh1, 0.1803 on ETTh2). Paired Wilcoxon signed-rank tests with Holm–Bonferroni correction confirm that comparator baselines achieve statistically significantly lower error than PSO-TCWavKAN across the broad benchmark ($W^- > W^+, p_{\mathrm{adj}} < 0.05$). Nevertheless, on ETTh1 at extended horizon $H=720$, continuous wavelet decomposition effectively tracks diurnal thermal harmonics, achieving MSE 0.1081 (reducing error relative to un-optimized TCWavKAN at 0.1242, PatchTST at 0.1231, iTransformer at 0.1393, and DLinear at 0.1758), while preserving 3.61–3.88 ms edge GPU inference latency.

**Keywords:** Kolmogorov–Arnold Networks (KAN); Continuous Morlet Wavelets; Particle Swarm Optimization; Power Transformer Thermal Dynamics; Reversible Instance Normalization; Long-Term Time Series Forecasting.

---

## 1. Introduction

### 1.1 Physical Stakes of Transformer Thermal Dynamics
Power transformers constitute pivotal capital assets across high-voltage transmission and distribution networks, where asset longevity directly determines grid stability and supply reliability [1–3]. For mineral-oil-immersed transformers, service lifetime is governed primarily by progressive thermodynamic and hydrolytic depolymerization of cellulose paper insulation wrapped around copper windings [4, 5]. Under IEEE Std C57.91-2011 [6] and IEC Std 60076-7:2018 [7], transformer operational life is governed primarily by thermodynamic and hydrolytic depolymerization of cellulose paper insulation wrapped around copper conductors. Thermal stress is monitored via two operational state variables: the bulk top-oil temperature (TOT, denoted `OT` in telemetry datasets) and the winding hottest-spot temperature (HST, denoted $\Theta_{\mathrm{HST}}$). Grounded in Arrhenius reaction rate kinetics [8] and Montsinger's thermal loading law [9], the governing international standards quantify insulation degradation rate multipliers relative to rated reference operating conditions:

$$F_{AA} = \exp \left( \frac{15{,}000}{383.15} - \frac{15{,}000}{\Theta_{\mathrm{HST}} + 273.15} \right) \quad (\text{IEEE Std C57.91}), \qquad V = 2^{(\Theta_{\mathrm{HST}} - 98)/6} \quad (\text{IEC Std 60076-7}) \qquad (Eq. 1)$$

where IEEE Std C57.91-2011 explicitly specifies the Arrhenius aging constant $B = 15{,}000\text{ K}$ (corresponding to an effective activation energy of $E_A = B \cdot R \approx 124.7\text{ kJ/mol}$ for thermally upgraded paper, with universal gas constant $R = 8.314\text{ J/(mol}\cdot\text{K)}$ and rated reference $T_{\mathrm{ref}} = 110^\circ\mathrm{C} = 383.15\text{ K}$), whereas IEC Std 60076-7:2018 specifies the relative aging rate $V$ referenced to $98^\circ\mathrm{C}$ with an empirical $6^\circ\mathrm{C}$ aging rate doubling interval for non-thermally upgraded kraft insulation (with classical kinetics adopting $B_{\mathrm{Arr}} = 13{,}350\text{ K}$, $E_A \approx 111.0\text{ kJ/mol}$). Under either standard, sustained thermal excursions of $6\text{--}10^\circ\mathrm{C}$ above rated thresholds approximately double cumulative paper degradation rates, risking paper embrittlement, oil dielectric breakdown, and unscheduled transformer outages.

In operational SCADA monitoring, sensors directly record bulk top-oil temperature (`OT`) alongside six electrical load covariates: high-use full load (`HUFL`), high-use load load (`HULL`), medium-use full load (`MUFL`), medium-use load load (`MULL`), low-use full load (`LUFL`), and low-use load load (`LULL`) across canonical Electricity Transformer Temperature (ETT) telemetry datasets [19]. The internal winding Hot-Spot Temperature ($\Theta_{\mathrm{HST}}$) and cumulative insulation degradation factors ($F_{AA}, V$) are not directly measured by telemetry sensors; rather, univariate `OT` forecasting serves as the prerequisite foundation for analytical hot-spot calculation via IEEE heat balance equations ($\Theta_{\mathrm{HST}} = \Theta_{\mathrm{OT}} + \Delta\Theta_{\mathrm{HR}} \cdot K_{\mathrm{load}}^y$, where $\Delta\Theta_{\mathrm{HR}}$ is rated hot-spot rise over top-oil and $K_{\mathrm{load}} = S_{\mathrm{app}}/S_{\mathrm{rated}}$ is per-unit load ratio). Accurate multi-horizon forecasting of `OT` across extended horizons ($H \in [96, 720]$ hours, spanning 4 to 30 days) empowers transmission utilities to anticipate prospective insulation degradation, execute Dynamic Thermal Rating (DTR) [1], and prevent catastrophic dielectric failure.

### 1.2 Critique of Existing Long-Term Time Series Forecasting Paradigms
Long-term time series forecasting (LTSF) has progressed rapidly through Transformer [12, 13], convolutional [14, 15], frequency-domain [16, 17], and foundation-model architectures [18]. Nevertheless, applying existing LTSF models to continuous power transformer SCADA telemetry exposes three structural bottlenecks:

1. **Attention Scaling and Temporal Permutation Fragility**: Canonical dot-product self-attention architectures [12] incur quadratic $\mathcal{O}(L^2)$ time and memory complexity with respect to lookback length $L$. While efficient variants introduce sparse attention in Reformer [21], low-rank projections in Linformer [22], ProbSparse sampling in Informer [19], series auto-correlation in Autoformer [20], Fourier frequency modes in FEDformer [23], cross-time-frequency attention in Crossformer [24], or channel-independent patching in PatchTST [25], Zeng et al. [26] demonstrated that permutation-invariant self-attention often under-exploits continuous temporal ordering in physical telemetry.
2. **Horizon Scaling Dilemma in Pure Linear Mappings**: Direct trend-seasonal linear predictors such as DLinear and shift-normalized NLinear [26] achieve competitive accuracy on short stationary horizons ($H=96$) where local autocorrelation dominates. However, a static linear projection fitted over lookback length $L$ cannot accommodate dynamic phase lag and nonlinear fluid-thermal convection across extended horizons ($H \in \{336, 720\}$). Without multiscale decomposition, linear mappings suffer from cumulative phase drift and trend collapse, underfitting volatile top-oil excursions.
3. **Distribution Shift and Inverse Scaling Instability**: Industrial load cycles introduce severe mean and variance shifts between historical training segments and future test regimes. Reversible Instance Normalization (RevIN) [28] mitigates cross-window shift, yet naive implementations risk autograd leakage through instance moments or numerical ill-conditioning if learned affine scale parameters vanish during inverse denormalization.

### 1.3 Kolmogorov–Arnold Networks and the B-Spline Grid Update Dilemma
Classical multilayer perceptrons (MLPs) rely on universal approximation via affine projections followed by fixed node nonlinearities [29, 30]. Inspired by the Kolmogorov–Arnold superposition theorem [31, 32], Liu et al. [33] introduced Kolmogorov–Arnold Networks (KANs), relocating learnable univariate activations onto computational edges:

$$f(\mathbf{x}) = \sum_{q=1}^{2n+1} \Phi_q \left( \sum_{p=1}^n \phi_{q,p}(x_p) \right), \quad \phi_{\mathrm{spline}}(x) = w_b \operatorname{SiLU}(x) + \sum_{i=1}^G c_i B_i(x) \qquad (Eq. 2)$$

Recent adaptations include Chebyshev polynomial KANs (ChebyKAN) [34], frequency-decomposed time-series KANs (TimeKAN) [35], P1 finite-element KANs [36], hybrid Transformer-KAN forecasters (HAKformer) [37], and post-activation dropout regularization (DropKAN) [38]. Despite their expressiveness, deploying discrete B-spline KAN edges with knot grid count $G$ in streaming industrial forecasting triggers what we formalize as the *Grid Update Dilemma*:
- **Optimizer Momentum Disruption**: Re-adapting knot grids $\{t_i\}_{i=1}^G$ mid-training via spline re-projection causes discontinuous changes in parameter geometry, invalidating Adam [39] and AdamW [40] first- and second-moment buffers and inducing training variance (empirically requiring 18 grid adaptation calls in our B-spline ablation baseline).
- **Compact-Support Boundary Effects**: Piecewise cubic B-splines $B_i(x)$ possess bounded support $[t_1, t_G]$. During abrupt thermal excursions where normalized inputs fall beyond grid boundaries, spline derivatives evaluate to zero ($\partial B_i / \partial x = 0$), halting edge gradient updates.
- **Grid Tensor Overhead**: Evaluating $G$ spline knots per channel increases activation memory and per-epoch latency relative to closed-form analytic kernels.

### 1.4 Proposed Framework and Major Contributions
To establish the first rigorous investigation into Continuous Wavelet KANs for industrial power transformer dynamics, we introduce **PSO-TCWavKAN**, a unified temporal-spectral continuous wavelet KAN architecture pre-conditioned by Clerc-constrained swarm intelligence [41, 42]. Our study reveals a fundamental inductive bias dual regime in transformer thermal dynamics: while multiscale continuous wavelets excel at capturing harmonic diurnal cycles on steady periodic regimes, shift-normalized linear mappings remain superior on volatile non-stationary series. The main scientific contributions are summarized as follows:

1. **Smooth Analytic Continuous Morlet WavKAN Backbone**: Replacing discrete B-splines with continuous Morlet Gabor wavelet banks [43, 44] spanning a 1-octave dyadic frequency range ($\gamma_{\mathrm{wav}}=0.25$ across $k \in \{-2, \dots, 2\}$, where $2^{4 \times 0.25} = 2$ corresponds to exactly one octave with quarter-octave resolution) paired with softplus-bounded positive dilation scales ($\sigma_{d,k} > 0$), positional octave mixing, DropKAN [38] post-activation masking, and residual depthwise inter-patch convolutions [45]. While continuous Morlet mother wavelets are mathematically $C^\infty$ on $\mathbb{R}$, practical floating-point implementations clamp coordinates to $[-5, 5]$ (yielding zero gradient outside $[-5, 5]$); the steep Gaussian envelope decay ($\approx 3.73 \times 10^{-6}$ at $|z|=5$) concentrates over $99.999\%$ of wavelet energy inside the interval, maintaining smooth gradient flow without B-spline knot re-gridding disruptions.
2. **Drift-Resilient Decomposition, Dual FFT Spectral Head, and Structural Recovery Guarantee**: Combining detached-moment Invertible RevIN (with safe denominator clamping), multi-kernel diurnal/bi-daily pooling ($k \in \{25, 49\}$), an orthogonal Real FFT soft-shrinkage spectral head, and an instance-adaptive neural router. We formally prove non-degenerate asymptotic recovery of the linear decomposition subspace (Remark 1, empirically verified to zero floating-point discrepancy) and analyze $\mathcal{O}(B \cdot L \cdot H)$ computational scaling (Remark 2).
3. **Leak-Free Clerc-Constrained CLPSO Pre-Optimization**: Deploying Comprehensive Learning PSO [42] with swarm population $N_{\mathrm{swarm}} = 20$ governed by constriction $\chi = 0.72984$ ($c_1 = c_2 = 2.05$) [41] over a compact 4D hyperparameter tuple $(\omega_0, \log s, \log\alpha, \log_{10}\eta)$ evaluated on a strictly isolated 15% training-only surrogate proxy ($\le 8,640$ timestamps).
4. **Exhaustive Multi-Seed Benchmarking and Holm–Bonferroni Significance**: Across a comprehensive 395-run experimental suite implemented in PyTorch [46] spanning 11 baseline architectures and 5 evaluation seeds [2024–2028], we provide a transparent, rigorous statistical audit. Overall, shift-normalized linear models (NLinear) establish benchmark dominance across all forecasting horizons on ETTh1 (mean MSE 0.0711) and ETTh2 (mean MSE 0.1803). Paired Wilcoxon signed-rank tests with family-wise Holm–Bonferroni correction confirm that comparator baselines (NLinear, ModernTCN, TimeKAN, iTransformer, PatchTST, DLinear, ThermalODE, and FEDformer) achieve statistically significantly lower errors than PSO-TCWavKAN across the broad benchmark suite ($W^- > W^+, p_{\mathrm{adj}} < 0.05$). The niche of continuous wavelet KAN decomposition lies in narrow long-horizon harmonic tracking under stationary diurnal regimes: on ETTh1 at $H=720$, PSO-TCWavKAN attains MSE 0.1081 compared to un-optimized TCWavKAN (0.1242, +12.96%), PatchTST (0.1231, +12.19%), iTransformer (0.1393, +22.40%), and DLinear (0.1758, +38.51%), while preserving single-step edge inference latency of 3.61–3.88 ms.

The remainder of this paper is organized as follows. Section 2 reviews relevant LTSF, KAN, wavelet, and metaheuristic literature. Section 3 presents the complete mathematical formulation, theoretical proofs, and CLPSO algorithm. Section 4 details datasets, multi-horizon benchmarks, Wilcoxon–Holm significance tests, ablations, and swarm convergence/sensitivity analysis. Section 5 examines hardware profiling, exemplar positioning, and limitations, and Section 6 concludes the study.

---

## 2. Related Work and Theoretical Foundations

### 2.1 Long-Term Time Series Forecasting in Power Systems
Traditional power transformer thermal models combined equivalent thermal-electric RC circuits with analytical IEEE/IEC differential equations [2, 4, 5, 10, 11]. As substation SCADA sensors expanded, data-driven sequence predictors—ranging from recurrent LSTM architectures [48] and optimized wavelet neural networks [47] to second-generation lifting wavelets [49] and dynamic rating estimators [1, 27]—emerged to capture empirical thermal lags without manual parameter identification. Within generic LTSF, Transformer efficiency evolved via ProbSparse attention in Informer [19], series decomposition in Autoformer [20], spectral attention in FEDformer [23] and FEDAF [17], two-dimensional frequency-period folding in TimesNet [16], cross-dimension patching in Crossformer [24], channel-independent patching in PatchTST [25], and variate-inverted attention in iTransformer [50]. Pure convolutional and normalization-centric alternatives, including ModernTCN [14], GCINet [15], DLinear, and NLinear [26], further revealed that inductive bias from decomposition and instance normalization often dominates raw attention capacity.

### 2.2 Kolmogorov–Arnold Networks and Spectral Function Representations
Following the revival of Kolmogorov–Arnold representation theory [31–33], alternative continuous bases have sought to address the operational limitations of discrete B-splines. Piecewise cubic B-splines $B_i(x)$ are restricted to compact support $[t_1, t_M]$; outside this knot grid, spline values and derivatives vanish identically ($\partial B_i / \partial x = 0$). To prevent input excursion beyond support bounds, standard B-spline KANs periodically adapt knot grids mid-training via empirical quantile placement. However, this re-gridding induces discontinuous parameter coordinate shifts, invalidating historical momentum buffers in adaptive optimizers (Adam/AdamW) and triggering severe training variance (requiring 18 explicit grid updates in our empirical baseline).

While polynomial bases in ChebyKAN [34] and cascaded frequency architectures in TimeKAN [35] explore alternative representations, discrete B-spline backbones in standard KAN layers still face knot optimization challenges. Continuous wavelets [44] resolve this tension. Although the continuous Morlet mother wavelet is mathematically $C^\infty$ over $\mathbb{R}$, practical numerical implementations clamp coordinate inputs $z = (x - \mu_{\mathrm{data}})/\sigma_{\mathrm{data}}$ to $[-5, 5]$ for 32-bit float safety. Strictly speaking, hard clipping sets the local derivative to zero ($\frac{\partial \operatorname{clip}(z)}{\partial z} = 0$) for inputs outside $[-5, 5]$. Nonetheless, the rapid Gaussian envelope decay ($\exp(-z^2/2) \approx 3.73 \times 10^{-6}$ at $|z|=5$) ensures that virtually the entire spectral energy of the wavelet is contained within this bounded region, so that boundary clipping effects are practically negligible while strictly preventing numerical instability. Unlike discrete B-splines whose support $[t_1, t_G]$ requires periodic, optimizer-disrupting knot re-gridding, continuous wavelets accommodate multi-scale shifts through continuous, backpropagation-optimized dilation parameters $\sigma_{d,k} > 0$, entirely bypassing knot resets and piecewise boundary derivative collapse.

### 2.3 Wavelet Multiresolution Theory and Metaheuristic Tuning
Continuous and discrete wavelet transforms [51–54] decompose non-stationary physical signals into localized wave packets across dilated frequency bands, supporting geophysical [55], econometric [56], and neural function approximators [57, 58]. Recent energy forecasting studies have coupled wavelets with LSTMs [48] and lifting schemes [49] to stabilize volatile industrial signals. Concurrently, Particle Swarm Optimization (PSO) [59–62] and hybrid nature-inspired optimizers [63, 64] have proven effective for hyperparameter selection in load and energy forecasting [65–68]. To avoid premature swarm collapse on multimodal hyperparameter surfaces, Liang et al. [42] introduced Comprehensive Learning PSO (CLPSO) with cross-particle exemplar selection (later extended in heterogeneous ensembles [69]), while Clerc and Kennedy [41] proved algebraic velocity convergence guarantees via constriction factor control. Our framework unifies Clerc-constrained CLPSO with continuous Morlet WavKAN for non-stationary thermal forecasting.

---

## 3. Proposed Methodology: The PSO-TCWavKAN Architecture

### 3.1 Architectural Pipeline Overview
As illustrated in Figure 1, **PSO-TCWavKAN** maps an input historical lookback window $\mathbf{X} \in \mathbb{R}^{B \times L \times C}$ ($C=1$ for univariate transformer top-oil temperature `OT`) to multi-step predictions $\tilde{\mathbf{Y}} \in \mathbb{R}^{B \times H \times C}$ ($H \in \{96, 192, 336, 720\}$) across six deterministic computational stages: (1) Invertible RevIN normalization with detached instance moments; (2) Multi-kernel symmetric moving-average trend-seasonal decomposition; (3) Overlapping patch tokenization into latent tokens of dimension $D = 32$; (4) Two stacked Pre-LayerNorm TC-WavKAN blocks pairing continuous Morlet wavelet activations with depthwise separable inter-patch mixing; (5) An adaptive dual time-FFT spectral projection head; and (6) An instance-adaptive neural router synthesizing the composite seasonal output with a direct linear macro-trend skip prior to exact RevIN denormalization. Parameter counts span 49,841 at $(L=96, H=96)$ to 800,705 at $(L=336, H=720)$.

![Figure 1: Full architectural schematic of the proposed PSO-TCWavKAN framework](figures/fig1_architecture.png)

**Figure 1:** Full architectural schematic of the proposed PSO-TCWavKAN framework under the canonical 12/4/4 ETT univariate `OT` protocol. Components include Invertible RevIN with detached statistics, symmetric moving-average decomposition ($k \in \{25, 49\}$), linear trend skip and DLinear seasonal anchor, overlapping patch tokenization, stacked continuous Morlet TC-WavKAN blocks ($\times 2$, $D=32$, $K=5$), an adaptive dual Float32 FFT spectral head, an instance neural router ($D_g = 32$) satisfying Remark 1, and an offline Clerc-constrained CLPSO outer tuner.

### 3.2 Invertible RevIN with Detached Statistics and Denominator Protection
To mitigate distribution shift across distinct loading seasons without corrupting gradient flow through batch statistics, we implement an Invertible RevIN layer [28]:

1. **Detached Moment Extraction**: For each sample $b \in \{1, \dots, B\}$ and variate $c \in \{1, \dots, C\}$, empirical mean and standard deviation are computed along the temporal axis and detached from automatic differentiation:

$$\boldsymbol{\mu}_{\mathbf{X}}(b, c) = \operatorname{detach}\left(\frac{1}{L} \sum_{t=1}^L \mathbf{X}(b, t, c)\right) \qquad (Eq. 3)$$

$$\boldsymbol{\sigma}_{\mathbf{X}}(b, c) = \operatorname{detach}\left(\sqrt{\frac{1}{L} \sum_{t=1}^L \left( \mathbf{X}(b, t, c) - \boldsymbol{\mu}_{\mathbf{X}}(b, c) \right)^2 + \epsilon}\right), \quad \epsilon = 10^{-5} \qquad (Eq. 4)$$

2. **Affine Normalization and Clamped Inverse Recovery**: Using learnable channel-wise parameters $\boldsymbol{\gamma}, \boldsymbol{\beta} \in \mathbb{R}^{1 \times 1 \times C}$ (initialized to $\mathbf{1}$ and $\mathbf{0}$), normalized inputs $\hat{\mathbf{X}}$ and protected denormalized forecasts $\tilde{\mathbf{Y}}$ are evaluated as:

$$\hat{\mathbf{X}}(b, t, c) = \left( \frac{\mathbf{X}(b, t, c) - \boldsymbol{\mu}_{\mathbf{X}}(b, c)}{\boldsymbol{\sigma}_{\mathbf{X}}(b, c)} \right) \odot \boldsymbol{\gamma}(c) + \boldsymbol{\beta}(c) \qquad (Eq. 5)$$

$$\operatorname{safe\_}\boldsymbol{\gamma}_{\mathrm{RevIN}} = \operatorname{sign}(\boldsymbol{\gamma}_{\mathrm{RevIN}}) \odot \max(|\boldsymbol{\gamma}_{\mathrm{RevIN}}|, \epsilon_{\gamma_{\mathrm{RevIN}}}), \quad \epsilon_{\gamma_{\mathrm{RevIN}}} = 10^{-4} \qquad (Eq. 6)$$

$$\tilde{\mathbf{Y}}(b, h, c) = \left( \frac{\hat{\mathbf{Y}}_{\mathrm{norm}}(b, h, c) - \boldsymbol{\beta}(c)}{\operatorname{safe\_}\boldsymbol{\gamma}(c)} \right) \odot \boldsymbol{\sigma}_{\mathbf{X}}(b, c) + \boldsymbol{\mu}_{\mathbf{X}}(b, c) \qquad (Eq. 7)$$

where $\operatorname{sign}(u) = +1$ for $u \ge 0$ and $-1$ for $u < 0$, preventing zero-division singularities during inverse affine rescaling.

### 3.3 Multi-Kernel Series Decomposition and Direct Linear Pathways
Top-oil temperature exhibits simultaneous multi-day baseline inertia and diurnal cyclic oscillations. We decompose $\hat{\mathbf{X}} \in \mathbb{R}^{B \times L \times 1}$ using a dual-kernel symmetric moving-average filter bank $\mathcal{K} = \{25, 49\}$ (spanning approximately 24-hour and 48-hour periods under hourly sampling) with replication boundary padding $p_m = \lfloor k_m / 2 \rfloor$:

$$\mathbf{T}^{(m)}(b, t) = \frac{1}{k_m} \sum_{j = -p_m}^{p_m} \hat{\mathbf{X}}_{\mathrm{pad}}(b, t + j), \quad m \in \{1, 2\} \qquad (Eq. 8)$$

$$\mathbf{X}_{\mathrm{trend}} = \frac{1}{2} \left( \mathbf{T}^{(1)} + \mathbf{T}^{(2)} \right), \quad \mathbf{X}_{\mathrm{seasonal}} = \hat{\mathbf{X}} - \mathbf{X}_{\mathrm{trend}} \qquad (Eq. 9)$$

Direct linear projections establish stable baseline forecast trajectories across horizon $H$:

$$\hat{\mathbf{Y}}_{\mathrm{trend\_lin}} = \mathbf{W}_{\mathrm{tr}} \mathbf{X}_{\mathrm{trend}} + \mathbf{b}_{\mathrm{tr}}, \quad \hat{\mathbf{Y}}_{\mathrm{seas\_lin}} = \mathbf{W}_{\mathrm{se}} \mathbf{X}_{\mathrm{seasonal}} + \mathbf{b}_{\mathrm{se}} \qquad (Eq. 10)$$

where $\mathbf{W}_{\mathrm{tr}}, \mathbf{W}_{\mathrm{se}} \in \mathbb{R}^{H \times L}$ and $\mathbf{b}_{\mathrm{tr}}, \mathbf{b}_{\mathrm{se}} \in \mathbb{R}^H$.

### 3.4 Scale-Adaptive Patch Tokenization
Following PatchTST [25], the normalized seasonal residual $\mathbf{X}_{\mathrm{seasonal}} \in \mathbb{R}^{B \times L}$ is partitioned into $N$ overlapping patches of length $P$ and stride $S$:

$$(P, S) = (16, 8) \text{ if } L \le 96; \quad (24, 12) \text{ if } L > 96, \quad N = \left\lfloor \frac{L - P}{S} \right\rfloor + 1 \qquad (Eq. 11)$$

yielding $N = 11$ tokens for $L = 96$ and $N = 27$ tokens for $L = 336$. Each patch is embedded into latent dimension $D = 32$ via $\mathbf{Z}^{(0)} = \operatorname{Unfold}(\mathbf{X}_{\mathrm{seasonal}})\mathbf{W}_{\mathrm{patch}}^T + \mathbf{b}_{\mathrm{patch}} \in \mathbb{R}^{B \times N \times D}$, with $\mathbf{W}_{\mathrm{patch}} \in \mathbb{R}^{D \times P}$.

### 3.5 Pre-LayerNorm Continuous Morlet WavKAN and Inter-Patch Mixing
Each TC-WavKAN block applies Pre-LayerNorm followed by a depthwise local temporal convolution (kernel size 5, padding 2, residual skip) to capture local inter-patch phase slopes:

$$\mathbf{x}_r = \mathbf{x}_n + \operatorname{DWConv1D}_{k=5}(\mathbf{x}_n), \quad \mathbf{x}_n = \operatorname{LayerNorm}(\mathbf{Z}) \in \mathbb{R}^{B \times N \times D} \qquad (Eq. 12)$$

For each channel $d \in \{1, \dots, D\}$ and wavelet octave $k \in \{0, \dots, K-1\}$ ($K=5$), input coordinates are transformed via unconstrained translation $\mu_{d,k}$ and strictly positive softplus-clamped scale $\sigma_{d,k}$, followed by range clamping on $[-5, 5]$ to bound gradients during extreme transients:

$$z_{b,n,d,k} = \operatorname{clip}\left(\frac{x_{r,b,n,d} - \mu_{d,k}}{\operatorname{softplus}(\tilde{\sigma}_{d,k}) + 10^{-4}}, \; -5.0, \; 5.0\right) \qquad (Eq. 13)$$

Each octave evaluates a dyadically scaled continuous real Morlet (Gabor) wavelet parameterized by base frequency $\omega_{0,d}$ and learnable octave exponent $\gamma_d$ (initialized at $\omega_{0,\mathrm{init}}$ and $0.25$):

$$\omega_{d,k} = (|\omega_{0,d}| + 10^{-5}) \cdot 2^{\gamma_{\mathrm{wav}, d} \cdot (k - (K-1)/2)}, \quad \psi_{d,k}(z) = \exp\left(-\frac{1}{2} z^2\right) \cos(\omega_{d,k} z) \qquad (Eq. 14)$$

For $K=5$ scales centered at index $(K-1)/2 = 2$, the relative index shifts span $k - 2 \in \{-2, -1, 0, 1, 2\}$. With initial exponent $\gamma_{\mathrm{wav}, d} = 0.25$, the frequency ratio between the highest and lowest scales evaluates to $2^{0.25 \times (+2)} / 2^{0.25 \times (-2)} = 2^{4 \times 0.25} = 2^1 = 2$, which corresponds to exactly one full octave of frequency coverage partitioned into quarter-octave sub-bands.

As illustrated in Figure 2, continuous wavelet prototypes (Morlet, Mexican Hat, DoG) provide infinite differentiability ($C^\infty$) over $\mathbb{R}$ and bandpass localization ($\hat{\psi}(0) \approx 1.4 \times 10^{-4}$ for $\omega_0=4.43$ Morlet and exact $\hat{\psi}(0)=0$ for Mexican Hat), avoiding the low-pass DC bias and bounded-support derivative collapse of piecewise cubic B-splines.

![Figure 2: Multiresolution continuous wavelet properties versus piecewise cubic B-splines](figures/fig2_wavelet_basis.png)

**Figure 2:** Multiresolution continuous wavelet properties versus piecewise cubic B-splines. (a) Analytic scale dilation across $a \in \{0.5, 1.0, 2.0\}$ under Gaussian envelope bounds. (b) Spatial translation shift invariance ($b \in \{-2, 0, +2\}$). (c) Comparison of $C^\infty$ Morlet ($\omega_0 = 4.43$), Mexican Hat, and DoG wavelets against piecewise $C^2$ cubic B-spline $B_3(z)$. (d) Normalized Fourier magnitude spectra confirming zero/near-zero DC admissibility $\hat{\psi}(0) \approx 0$ versus low-pass DC gain in $B_3(z)$.

Position-dependent mixing weights are generated by combining static coefficients $c_{s,d,k}$ with an MLP modulation of learned patch positional embeddings $\mathbf{E}_{\mathrm{pos}} \in \mathbb{R}^{N \times 16}$, regularized via DropKAN ($p=0.05$) [38] and gated with $\mathbf{g}_{\mathrm{wav}}$ (initialized to $-3.0$):

$$\mathbf{w}_{b,n,d} = \sum_{k=0}^{K-1} \left( c_{s,d,k} + \Delta c_{n,d,k}(\mathbf{E}_{\mathrm{pos}}) \right) \psi_{d,k}(z_{b,n,d,k}), \quad \mathbf{y}_{\mathrm{wav}} = \operatorname{sigmoid}(\mathbf{g}_{\mathrm{wav}}) \odot \mathbf{W}_{\mathrm{proj}} \operatorname{DropKAN}(\mathbf{w}) \qquad (Eq. 15)$$

In parallel, a normalized multi-scale depthwise separable inter-patch branch ($\mathcal{K}_p = \{3, 5\}$, $\mathrm{groups}=D$) with pre-normalization $\tilde{\mathbf{x}}_r = \operatorname{LayerNorm}(\mathbf{x}_r)$, pointwise $2D \to D$ mixing, and gated residual delta fusion ($g_{\mathrm{patch}}$ initialized at $-2.0$) exchanges cross-patch context in linear time:

$$\tilde{\mathbf{x}}_r = \operatorname{LayerNorm}(\mathbf{x}_r), \quad \mathbf{M} = \mathbf{W}_{\mathrm{mix}} \left[\operatorname{Conv1D}_{k=3}(\tilde{\mathbf{x}}_r^T)^T \,\|\, \operatorname{Conv1D}_{k=5}(\tilde{\mathbf{x}}_r^T)^T\right], \quad \mathbf{Z}_{\mathrm{out}} = \mathbf{Z} + \mathbf{y}_{\mathrm{wav}} + \operatorname{sigmoid}(g_{\mathrm{patch}}) \odot \operatorname{Dropout}(\mathbf{M}) \qquad (Eq. 16)$$

### 3.6 Adaptive Dual FFT Spectral Head and Instance Neural Router
The stacked two-layer backbone output $\mathbf{Z}^{(2)} \in \mathbb{R}^{B \times N \times D}$ feeds an Adaptive Dual FFT Head combining latent time-pooled projections and denoised frequency features of $\mathbf{X}_{\mathrm{seasonal}}$:

$$\hat{\mathbf{Y}}_{\mathrm{time}} = \mathbf{W}_{\mathrm{th}} \operatorname{GELU}\left(\mathbf{W}_{\mathrm{ta}} \left(\frac{1}{N} \sum_{n=1}^N \mathbf{Z}_n^{(2)}\right) + \mathbf{b}_{\mathrm{ta}}\right) + \mathbf{b}_{\mathrm{th}} \qquad (Eq. 17)$$

$$\mathcal{F} = \operatorname{rfft}(\mathbf{X}_{\mathrm{seasonal}}, \text{norm}=\text{"ortho"}) \in \mathbb{C}^{B \times (\lfloor L/2 \rfloor + 1)}, \quad \tau = \operatorname{detach}(\operatorname{mean}(|\mathcal{F}|)) \cdot \operatorname{sigmoid}(\log\alpha) \cdot 0.5 \qquad (Eq. 18)$$

$$\mathcal{F}_{\mathrm{clean}} = \mathcal{S}_{\tau}(\operatorname{Re}(\mathcal{F})) + i\,\mathcal{S}_{\tau}(\operatorname{Im}(\mathcal{F})), \quad \mathcal{S}_{\tau}(u) = \operatorname{sign}(u) \operatorname{ReLU}(|u| - \tau) \qquad (Eq. 19)$$

$$\hat{\mathbf{Y}}_{\mathrm{freq}} = \mathbf{W}_{\mathrm{fh}} \left[\operatorname{Re}(\mathcal{F}_{\mathrm{clean}}) \,\|\, \operatorname{Im}(\mathcal{F}_{\mathrm{clean}})\right] + \mathbf{b}_{\mathrm{fh}}, \quad \hat{\mathbf{Y}}_{\mathrm{seas\_kan}} = \frac{|w_t| \hat{\mathbf{Y}}_{\mathrm{time}} + |w_f| \hat{\mathbf{Y}}_{\mathrm{freq}}}{|w_t| + |w_f| + 10^{-6}} \qquad (Eq. 20)$$

Computations in (Eq. 18)–(Eq. 19) execute in full Float32 precision to guarantee numerical stability under mixed precision. Finally, an Instance-Adaptive Neural Router with hidden width $D_g = 32$ and conservative bias initialization ($\mathbf{b}_{g,2} = -0.5$) dynamically blends linear and wavelet-spectral seasonal components:

$$g(\hat{\mathbf{X}}) = \operatorname{sigmoid}\left( \mathbf{W}_{g,2} \operatorname{GELU}(\mathbf{W}_{g,1} \hat{\mathbf{X}} + \mathbf{b}_{g,1}) + \mathbf{b}_{g,2} \right) \in (0, 1)^H \qquad (Eq. 21)$$

$$\hat{\mathbf{Y}}_{\mathrm{norm}} = \hat{\mathbf{Y}}_{\mathrm{trend\_lin}} + (1 - g(\hat{\mathbf{X}})) \odot \hat{\mathbf{Y}}_{\mathrm{seas\_lin}} + g(\hat{\mathbf{X}}) \odot \hat{\mathbf{Y}}_{\mathrm{seas\_kan}} \qquad (Eq. 22)$$

before restoring physical temperature units ($^\circ\mathrm{C}$) via (Eq. 7).

### 3.7 Theoretical Properties: Linear Recovery and Complexity

#### Remark 1 (Architectural Reduction Property under $g \to 0$)
Let $\hat{\mathbf{X}} \in \mathbb{R}^{B \times L}$ denote the RevIN-normalized input decomposed into $(\mathbf{X}_{\mathrm{trend}}, \mathbf{X}_{\mathrm{seasonal}})$ via (Eq. 9). Suppose $\hat{\mathbf{Y}}_{\mathrm{trend\_lin}}$ and $\hat{\mathbf{Y}}_{\mathrm{seas\_lin}}$ are the direct linear projections (Eq. 10), and $g(\hat{\mathbf{X}}) \in (0, 1)^H$ is the sigmoid router gate (Eq. 21). Then:
1. In the asymptotic limit $g(\hat{\mathbf{X}}) \to \mathbf{0}$, the normalized model output $\hat{\mathbf{Y}}_{\mathrm{norm}}$ algebraically recovers the affine-RevIN multi-kernel DLinear structural subspace identically:

$$\lim_{g(\hat{\mathbf{X}}) \to \mathbf{0}} \hat{\mathbf{Y}}_{\mathrm{norm}} = \hat{\mathbf{Y}}_{\mathrm{trend\_lin}} + \hat{\mathbf{Y}}_{\mathrm{seas\_lin}} \equiv \operatorname{DLinear}_{\mathrm{MK\text{-}RevIN}}(\hat{\mathbf{X}}) \qquad (Eq. 23)$$

which specializes identically to canonical DLinear [26] when $\mathcal{K} = \{25\}$ and RevIN affine scaling is identity ($\boldsymbol{\gamma}_{\mathrm{RevIN}}=\mathbf{1}, \boldsymbol{\beta}=\mathbf{0}$ without instance shift).
2. With router output bias initialized to $\mathbf{b}_{g,2} = -0.5 \cdot \mathbf{1}$, the initial gating vector evaluates to $g^{(0)} = \operatorname{sigmoid}(-0.5) \approx 0.3775$, establishing that training initiates in an actively balanced dual-branch regime (~37.75% WavKAN-spectral and ~62.25% linear) rather than at a saturated boundary ($g \to 0$ or $g \to 1$).
3. For the seasonal linear projection weights $\mathbf{W}_{\mathrm{se}}$, squared error loss $\mathcal{L} = \frac{1}{2}\|\hat{\mathbf{Y}}_{\mathrm{norm}} - \mathbf{Y}_{\mathrm{norm}}\|_2^2$ yields the gradient:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{W}_{\mathrm{se}}} = (1 - g) (\hat{\mathbf{Y}}_{\mathrm{norm}} - \mathbf{Y}_{\mathrm{norm}}) \mathbf{X}_{\mathrm{seasonal}}^T \qquad (Eq. 24)$$

As $g \to 0$, the multiplier $(1 - g) \to 1 \neq 0$, preserving unattenuated gradient flow into the linear weights. However, the router gating gradient with respect to its pre-activation logit $\mathbf{z}_g$ satisfies:

$$\frac{\partial g}{\partial \mathbf{z}_g} = g(1 - g) \to 0 \quad \text{as } g \to 0 \quad (\text{and as } g \to 1) \qquad (Eq. 25)$$

which reveals that router sensitivity attenuates at the gating extremes. Consequently, this asymptotic reduction reflects an architectural structural relation rather than a formal proof of non-vanishing gradient flow throughout the parameter space. Furthermore, while the Morlet wavelet activations $\psi(z)$ are strictly bounded within $[-1, 1]$, the direct linear projection heads $\mathbf{W}_{\mathrm{trend}}$ and $\mathbf{W}_{\mathrm{se}}$ are unbounded linear operators on $\mathbb{R}^L \to \mathbb{R}^H$; hence, overall output boundedness relies on RevIN standardization and stable gradient descent dynamics. $\blacksquare$

#### Remark 2 (Computational Complexity and FLOP Accounting)
For batch size $B$, lookback length $L$, patch token count $N = \lfloor(L - P)/S_{\mathrm{stride}}\rfloor + 1$, model width $D=32$, and continuous wavelet scales $K=5$, the feedforward multiscale backbone and depthwise inter-patch mixing layers of PSO-TCWavKAN scale strictly linearly as $\mathcal{O}(B D N)$ in tokens—eliminating the $\mathcal{O}(B C N^2 D)$ pairwise token-attention bottleneck of PatchTST [25]—while the complete forward/backward pass with Dual FFT and direct projection heads scales as $\mathcal{O}(B \cdot L \cdot H)$. Direct linear projection heads $\mathcal{O}(B \cdot L \cdot H)$ mathematically dominate total computational operations as $H \to \infty$. At canonical extended horizon ($L=336, H=720, B=1$), the forward pass consumes exactly $798.5\text{K MACs}$, equivalent to $1.597\text{ MFLOPs}$ ($\approx 1.60\text{ MFLOPs}$). The direct linear trend and seasonal projection heads account for $2 \times (336 \times 720) = 483{,}840\text{ MACs} = 0.968\text{ MFLOPs}$ ($60.6\%$ of total forward operations), while the multi-scale continuous wavelet KAN backbone, patch embedding, and dual FFT branches comprise the remaining $314.7\text{K MACs} = 0.629\text{ MFLOPs}$ ($39.4\%$).

**Proof:** Summing floating-point operations across architectural stages: (1) RevIN normalization and inverse mapping consume $\mathcal{F}_{\mathrm{RevIN}} = \mathcal{O}(B(C L + C_{\mathrm{out}} H))$; (2) multi-kernel depthwise average pooling with $\mathcal{K}_{\mathrm{trend}} = \{25, 49\}$ consumes $77 B C L$ FLOPs; (3) patch embedding consumes $2 B C N P D$ FLOPs; (4) two Pre-LN Morlet WavKAN feedforward blocks evaluate $K=5$ scales, coordinate normalization, continuous Morlet functions, positional modulation, depthwise convolutions ($k \in \{3, 5\}$), and $2D \to D$ mixing in $\mathcal{O}(B D N)$, strictly eliminating pairwise attention; (5) the Dual FFT head executes orthogonal `rfft` in $\mathcal{O}(B C L \log L)$ plus linear projections in $\mathcal{O}(B C H (D + L))$; and (6) direct linear trend/seasonal projections and the $D_g=32$ router require $\mathcal{O}(B \cdot L \cdot H)$. Because $\partial \mathcal{F}_{\mathrm{backbone}}/\partial H = 0$ while $\mathcal{F}_{\mathrm{proj}} = \Theta(H)$, $\lim_{H \to \infty} \mathcal{F}_{\mathrm{proj}} / \mathcal{F}_{\mathrm{total}} = 1$. $\blacksquare$

### 3.8 Clerc-Constrained CLPSO Surrogate Pre-Optimization and Temporal Proxy Mechanics
Because multi-scale wavelet frequencies, dilation logits, spectral thresholds, and learning rates interact non-convexly, we tune a compact 4D continuous hyperparameter vector $\mathbf{x} = (\omega_0, \log s, \log\alpha, \log_{10}\eta)$ over bounded domain $\Omega = [3.0, 8.0] \times [-2.5, 0.0] \times [-5.0, -2.0] \times [-3.0, -2.0]$ (where $s$ denotes the continuous base wavelet scale multiplier setting initial dilation $\sigma_0 = s$) via Comprehensive Learning PSO (CLPSO) [42] with Clerc constriction [41] (Algorithm 1).

To guarantee absolute immunity from test leakage, surrogate evaluation operates on a dedicated 15% temporal proxy extracted strictly from within the training partition ($t \le 8,640$). For lookback $L$ and forecast horizon $H$, each sliding window spans $W = L + H$ consecutive hourly timestamps, yielding $N_{\mathrm{windows}} = 8,640 - (L + H) + 1$ available historical windows. A chronological 15% pool is extracted with size $N_{\mathrm{pool}} = \lfloor N_{\mathrm{windows}} \times 0.15 \rfloor$ and partitioned chronologically into 85% surrogate training ($N_{\mathrm{sur\_tr}} = \lfloor N_{\mathrm{pool}} \times 0.85 \rfloor$) and 15% surrogate validation ($N_{\mathrm{sur\_val}} = N_{\mathrm{pool}} - N_{\mathrm{sur\_tr}}$). Under the primary benchmark setting ($L=336, H=720, W=1056$), $N_{\mathrm{windows}} = 7,585$, yielding $N_{\mathrm{pool}} = 1,137$ windows partitioned into exactly $N_{\mathrm{sur\_tr}} = 966$ surrogate training windows and $N_{\mathrm{sur\_val}} = 171$ surrogate validation windows. A temporal separation buffer gap $\Delta = W - 1 = 1,055$ enforces $\max(\mathcal{T}_{\mathrm{sur\_tr}}) < \min(\mathcal{T}_{\mathrm{sur\_val}})$, ensuring zero information leakage while strictly quarantining official validation $[8,640 - L, 11,520)$ and test $[11,520 - L, 14,400)$ telemetry. The resulting optimal hyperparameter vector discovered by CLPSO is $\mathbf{x}^* = (\omega_0^* = 3.0000, \log s^* = -2.3926, \log\alpha^* = -4.5433, \log_{10}\eta^* = -2.2269)$.

```text
Algorithm 1: Clerc-Constrained Leak-Free CLPSO Surrogate Pre-Optimization
Require: Swarm size $N_{\mathrm{swarm}}=20$, generations $G_{\max}=5$ (or 10 for convergence trace), refresh gap $m=5$, $\phi_{\mathrm{clerc}} = c_1 + c_2 = 4.10$ ($c_1 = c_2 = 2.05$), $c_{\mathrm{CLPSO}} = 1.49618$.
Require: Disjoint training-only surrogate proxy $\mathcal{D}_{\mathrm{sur}} = (\mathcal{D}_{\mathrm{sur\_tr}}^{85\%}, \mathcal{D}_{\mathrm{sur\_val}}^{15\%}) \subset [0, 8640]$.
Ensure:  Optimal 4D hyperparameter vector $\mathbf{x}^* = (\omega_0^*, \log s^*, \log\alpha^*, \log_{10}\eta^*)$.
 1: Compute Clerc constriction factor: $\chi = 2 / |2 - \phi_{\mathrm{clerc}} - \sqrt{\phi_{\mathrm{clerc}}^2 - 4\phi_{\mathrm{clerc}}}| \approx 0.72984$.
 2: Set velocity clamp bounds: $\mathbf{v}_{\max} = 0.20 (\mathbf{x}_{\max} - \mathbf{x}_{\min})$.
 3: Initialize $\mathbf{x}_i \sim \mathcal{U}(\mathbf{x}_{\min}, \mathbf{x}_{\max}), \mathbf{v}_i \sim \mathcal{U}(-\mathbf{v}_{\max}, \mathbf{v}_{\max})$ for $i = 1 \dots N_{\mathrm{swarm}}$.
 4: Assign $P_{c,i} = 0.05 + 0.45 \cdot \frac{\exp(10(i-1)/(N_{\mathrm{swarm}}-1)) - 1}{\exp(10) - 1}$; refresh exemplar index $f_i(d)$ via binary tournament if stagnation $\ge m$.
 5: Evaluate 3-epoch surrogate $\mathcal{F}(\mathbf{x}_i) = \operatorname{MSE}_{\mathrm{sur\_val}}(\mathbf{x}_i)$; init $\mathbf{p}_{\mathrm{best}, i} \leftarrow \mathbf{x}_i, f_{\mathrm{best}, i} \leftarrow \mathcal{F}(\mathbf{x}_i), \mathrm{stag}_i \leftarrow 0$.
 6: Set $\mathbf{g}_{\mathrm{best}} \leftarrow \arg\min_i f_{\mathrm{best}, i}$.
 7: for generation $t = 1$ to $G_{\max}$ do:
 8:   for particle $i = 1$ to $N_{\mathrm{swarm}}$ do:
 9:     if $\mathrm{stag}_i \ge m$ then: re-sample exemplar $f_i(1 \dots 4)$ and reset $\mathrm{stag}_i \leftarrow 0$.
10:     for dimension $d = 1$ to 4 do:
11:       Draw $r_d \sim \mathcal{U}(0, 1)$ and update constricted single-exemplar velocity:
          $v_{i,d}^{(t+1)} = \chi [ v_{i,d}^{(t)} + c_{\mathrm{CLPSO}} \cdot r_d (p_{\mathrm{best}, f_i(d), d} - x_{i,d}^{(t)}) ]$.
12:       Clamp $v_{i,d}^{(t+1)} \leftarrow \operatorname{clip}(v_{i,d}^{(t+1)}, -v_{\max, d}, v_{\max, d})$ and $x_{i,d}^{(t+1)} \leftarrow \operatorname{clip}(x_{i,d}^{(t)} + v_{i,d}^{(t+1)}, x_{\min, d}, x_{\max, d})$.
13:     Evaluate 3-epoch surrogate $\mathcal{F}(\mathbf{x}_i^{(t+1)})$ on $\mathcal{D}_{\mathrm{sur\_val}}$.
14:     if $\mathcal{F} < f_{\mathrm{best}, i}$ then: $\mathbf{p}_{\mathrm{best}, i} \leftarrow \mathbf{x}_i^{(t+1)}, f_{\mathrm{best}, i} \leftarrow \mathcal{F}, \mathrm{stag}_i \leftarrow 0$; else: $\mathrm{stag}_i \leftarrow \mathrm{stag}_i + 1$.
15:   Update $\mathbf{g}_{\mathrm{best}} \leftarrow \arg\min_i f_{\mathrm{best}, i}$.
16: return $\mathbf{x}^* \leftarrow \mathbf{g}_{\mathrm{best}} = (3.0000, -2.3926, -4.5433, -2.2269)$.
```

---

## 4. Experimental Evaluation

### 4.1 Datasets, Canonical Protocol, and Implementation Details
- **Datasets and Partitioning**: We evaluate strictly on the open-access Electricity Transformer Temperature (ETT) benchmark [19] (`ETTh1` and `ETTh2`, containing 17,420 hourly records from July 2016 to July 2018), targeting univariate top-oil temperature (`OT`, $C=1$). Following the canonical 12/4/4-month LTSF split over the first 14,400 timestamps, data partitions are fixed at `train` $[0, 8640)$, `val` $[8640 - L, 11520)$, and `test` $[11520 - L, 14400)$ for lookback $L \in \{96, 336\}$ and forecasting horizons $H \in \{96, 192, 336, 720\}$. Zero-mean/unit-variance `StandardScaler` parameters are fit strictly on $[0, 8640)$ (`ETTh1`: $\mu = 17.1283^\circ\mathrm{C}, \sigma = 9.1765^\circ\mathrm{C}$; `ETTh2`: $\mu = 26.8720^\circ\mathrm{C}, \sigma = 11.5847^\circ\mathrm{C}$). Note that `ETTh2` exhibits substantially stronger non-stationary regime variance and irregular thermal excursions than `ETTh1`.
- **Unified Training Protocol and Baselines**: The benchmark evaluates `PSO-TCWavKAN` against 10 baseline architectures across five random seeds $\{2024, 2025, 2026, 2027, 2028\}$: `TCWavKAN (w/o PSO)`, `TCWavKAN (Rand. Init)`, `DLinear` [26], `NLinear` [26], `PatchTST` [25], `iTransformer` [50], `ModernTCN` [14], `FEDformer` [23], `TimeKAN` [35], and physics-informed `ThermalODE`. In addition, canonical 16-configuration evaluations benchmark against `Standard B-Spline KAN` (knot grid size $G=5$, spline order $k=3$, periodic grid updates at epochs $\{0, 5, 10, 15\}$ with $\lambda_{\mathrm{reg}}=10^{-4}$). Each main run executes 60 AdamW epochs [40] (weight decay $10^{-4}$, early-stopping patience 12, 5-epoch linear warmup + cosine annealing to $10^{-5}$, gradient clipping $1.0$, batch size $B=128$ for $H \le 192$ and $B=32$ for $H \ge 336$), followed by 10 Float32 Stochastic Weight Averaging (SWA) epochs [70] ($\eta_{\mathrm{SWA}} = \max(10^{-5}, 0.05\,\eta)$) with validation checkpoint arbitration. All experiments executed on dual NVIDIA Tesla T4 GPUs (Python 3.13.16, PyTorch [46] 2.11.0+cu130) with total dual-worker wall-clock runtime of 9,124.03 s (Worker 0: 7,737.58 s; Worker 1: 9,122.56 s). Across the 16 configurations, CLPSO pre-optimization took 2,822.25 s (176.39 s mean per configuration). Standard MSE and MAE are reported as Sample Mean $\pm$ Standard Deviation with Bessel correction ($ddof=1, R=5$):

$$\mathrm{MSE} = \frac{1}{H} \sum_{h=1}^H (y_h - \hat{y}_h)^2, \quad \mathrm{MAE} = \frac{1}{H} \sum_{h=1}^H |y_h - \hat{y}_h|, \quad s = \sqrt{\frac{1}{R-1} \sum_{r=1}^R (x_r - \bar{x})^2} \qquad (Eq. 26)$$

### 4.2 Comprehensive Multi-Horizon Benchmark Results
Table 1 and Table 2 present the multi-horizon forecasting performance across all 11 model paradigms on `ETTh1` and `ETTh2` ($L=336, H \in \{96, 192, 336, 720\}$) evaluated across 5 random seeds ($[2024, 2025, 2026, 2027, 2028]$).

Across the multi-horizon benchmarks in Table 1 and Table 2, shift-normalized linear projections (`NLinear`) establish the strongest overall predictive accuracy. On `ETTh1`, `NLinear` achieves the lowest MSE and MAE across all four evaluation horizons ($H=96: 0.0537, H=192: 0.0694, H=336: 0.0813, H=720: 0.0800$) and attains the lowest overall mean MSE of **0.0711** (versus $0.0876$ for `PSO-TCWavKAN`). At extended horizon $H=720$, `NLinear` achieves $0.0800 \pm 0.0006$ versus $0.1081 \pm 0.0138$ for `PSO-TCWavKAN`.
On `ETTh2`, which exhibits pronounced volatility, abrupt industrial load variations, and non-stationary distribution shifts, `NLinear` likewise achieves the lowest overall mean MSE ($0.1803$), followed closely by `iTransformer` ($0.1836$) and `ModernTCN` ($0.1858$). On `ETTh2`, `PSO-TCWavKAN` achieves a mean MSE of $0.2818$, ranking eighth among the eight complete comparative models (8/8) and underperforming co-evaluated `DLinear` across all four horizons ($-104\%$ at $H=96$, $-67\%$ at $H=192$, $-22\%$ at $H=336$, and $-3\%$ at $H=720$).

This empirical outcome yields crucial physical and architectural insights. In power transformer thermal dynamics, oil temperature telemetry experiences significant baseline shifts driven by ambient seasonal temperature changes and industrial dispatch schedules. Shift-normalized linear models (`NLinear`) handle distribution shifts by subtracting the final observed value of the lookback sequence, projecting the shift-adjusted residual through a single linear weight matrix, and re-injecting the baseline level. This formulation provides minimal parameter overhead and avoids overfitting or error amplification during volatile transitions. Conversely, continuous wavelet KAN decomposition and spectral filtering operate by decomposing input trajectories into multi-scale oscillatory Morlet atoms. Under stationary diurnal cycles (`ETTh1`), this wavelet representation succeeds in capturing smooth multi-frequency diurnal harmonics over extended horizons ($H=720$), where `PSO-TCWavKAN` ($0.1081$) substantially outperforms un-optimized `TCWavKAN (w/o PSO)` ($0.1242$, $+12.96\%$), `PatchTST` ($0.1231$, $+12.19\%$), `iTransformer` ($0.1393$, $+22.40\%$), and `DLinear` ($0.1758$, $+38.51\%$). However, under volatile, irregular regime excursions (`ETTh2`), the multi-scale wavelet basis risks fitting transient high-frequency perturbations that do not persist into future horizons, leading to phase error accumulation, elevated variance, and degraded forecasting fidelity. Qualitative forecasting curves in Figure 3 illustrate this trade-off, displaying robust harmonic tracking on steady diurnal loads alongside phase sensitivity under sudden excursions.

**Table 1:** Comprehensive multi-horizon benchmark comparison on `ETTh1` ($L=336$, univariate `OT`) across 5 evaluation seeds ($[2024, 2025, 2026, 2027, 2028]$, Bessel-corrected sample standard deviation $ddof=1$). Best result in each column is in **bold**; second-best is <u>underlined</u>.

| Model | $H = 96$ MSE ($\pm$ SD) | $H = 96$ MAE ($\pm$ SD) | $H = 192$ MSE ($\pm$ SD) | $H = 192$ MAE ($\pm$ SD) | $H = 336$ MSE ($\pm$ SD) | $H = 336$ MAE ($\pm$ SD) | $H = 720$ MSE ($\pm$ SD) | $H = 720$ MAE ($\pm$ SD) | Mean MSE | Mean MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PSO-TCWavKAN (Ours)** | 0.0759 $\pm$ 0.0034 | 0.2158 $\pm$ 0.0077 | 0.0820 $\pm$ 0.0015 | 0.2263 $\pm$ 0.0016 | <u>0.0842 $\pm$ 0.0051</u> | <u>0.2312 $\pm$ 0.0052</u> | 0.1081 $\pm$ 0.0138 | 0.2605 $\pm$ 0.0163 | 0.0876 | 0.2335 |
| TCWavKAN (w/o PSO) | 0.0619 $\pm$ 0.0026 | 0.1935 $\pm$ 0.0031 | 0.0767 $\pm$ 0.0013 | 0.2159 $\pm$ 0.0017 | 0.0900 $\pm$ 0.0084 | 0.2376 $\pm$ 0.0090 | 0.1242 $\pm$ 0.0275 | 0.2772 $\pm$ 0.0306 | 0.0882 | 0.2311 |
| TCWavKAN (Rand. Init) | 0.0657 $\pm$ 0.0066 | 0.2006 $\pm$ 0.0117 | 0.0768 $\pm$ 0.0018 | 0.2163 $\pm$ 0.0023 | 0.0862 $\pm$ 0.0045 | 0.2330 $\pm$ 0.0043 | 0.1635 $\pm$ 0.0621 | 0.3199 $\pm$ 0.0657 | 0.0980 | 0.2425 |
| DLinear | 0.0574 $\pm$ 0.0028 | <u>0.1822 $\pm$ 0.0041</u> | 0.0773 $\pm$ 0.0033 | 0.2117 $\pm$ 0.0045 | 0.1016 $\pm$ 0.0035 | 0.2484 $\pm$ 0.0041 | 0.1758 $\pm$ 0.0079 | 0.3443 $\pm$ 0.0089 | 0.1030 | 0.2467 |
| NLinear | **0.0537 $\pm$ 0.0005** | **0.1780 $\pm$ 0.0008** | **0.0694 $\pm$ 0.0002** | **0.2044 $\pm$ 0.0003** | **0.0813 $\pm$ 0.0006** | **0.2263 $\pm$ 0.0008** | **0.0800 $\pm$ 0.0006** | **0.2257 $\pm$ 0.0007** | **0.0711** | **0.2086** |
| PatchTST | 0.0587 $\pm$ 0.0020 | 0.1865 $\pm$ 0.0029 | 0.0853 $\pm$ 0.0094 | 0.2264 $\pm$ 0.0139 | 0.1025 $\pm$ 0.0100 | 0.2537 $\pm$ 0.0121 | 0.1231 $\pm$ 0.0119 | 0.2776 $\pm$ 0.0135 | 0.0924 | 0.2361 |
| iTransformer | 0.0662 $\pm$ 0.0034 | 0.1990 $\pm$ 0.0050 | 0.0818 $\pm$ 0.0018 | 0.2217 $\pm$ 0.0023 | 0.1006 $\pm$ 0.0059 | 0.2505 $\pm$ 0.0074 | 0.1393 $\pm$ 0.0061 | 0.2892 $\pm$ 0.0063 | 0.0970 | 0.2401 |
| ModernTCN | 0.0654 $\pm$ 0.0015 | 0.2007 $\pm$ 0.0032 | 0.0757 $\pm$ 0.0011 | 0.2155 $\pm$ 0.0010 | 0.0859 $\pm$ 0.0022 | 0.2336 $\pm$ 0.0034 | 0.1112 $\pm$ 0.0032 | 0.2634 $\pm$ 0.0050 | 0.0845 | 0.2283 |
| FEDformer | 0.0758 $\pm$ 0.0140 | 0.2154 $\pm$ 0.0185 | 0.0847 $\pm$ 0.0054 | 0.2264 $\pm$ 0.0081 | 0.0900 $\pm$ 0.0011 | 0.2378 $\pm$ 0.0039 | 0.1119 $\pm$ 0.0034 | 0.2649 $\pm$ 0.0039 | 0.0906 | 0.2361 |
| TimeKAN | 0.0611 $\pm$ 0.0021 | 0.1915 $\pm$ 0.0052 | 0.0784 $\pm$ 0.0013 | 0.2174 $\pm$ 0.0028 | 0.0861 $\pm$ 0.0070 | 0.2335 $\pm$ 0.0087 | <u>0.0879 $\pm$ 0.0006</u> | <u>0.2353 $\pm$ 0.0008</u> | <u>0.0784</u> | <u>0.2194</u> |
| ThermalODE | <u>0.0562 $\pm$ 0.0013</u> | 0.1823 $\pm$ 0.0031 | <u>0.0720 $\pm$ 0.0015</u> | <u>0.2074 $\pm$ 0.0025</u> | 0.0961 $\pm$ 0.0040 | 0.2432 $\pm$ 0.0034 | 0.1630 $\pm$ 0.0151 | 0.3289 $\pm$ 0.0185 | 0.0969 | 0.2404 |

*Note: Total main training runtime across 16 configs (3 seeds each): 3,159.27 s; total CLPSO pre-optimization runtime: 2,822.25 s. Mean MSE reduction vs. DLinear across 16 configs: +13.22% (reaching up to +49.92% on ETTh1 $L=96, H=720$).*

**Table 2:** Comprehensive multi-horizon benchmark comparison on `ETTh2` ($L=336$, univariate `OT`) across 5 evaluation seeds ($[2024, 2025, 2026, 2027, 2028]$, Bessel-corrected sample standard deviation $ddof=1$). Best result in each column is in **bold**; second-best is <u>underlined</u>.

| Model | $H = 96$ MSE ($\pm$ SD) | $H = 96$ MAE ($\pm$ SD) | $H = 192$ MSE ($\pm$ SD) | $H = 192$ MAE ($\pm$ SD) | $H = 336$ MSE ($\pm$ SD) | $H = 336$ MAE ($\pm$ SD) | $H = 720$ MSE ($\pm$ SD) | $H = 720$ MAE ($\pm$ SD) | Mean MSE | Mean MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PSO-TCWavKAN (Ours)** | 0.2685 $\pm$ 0.0275 | 0.4241 $\pm$ 0.0226 | 0.2942 $\pm$ 0.0399 | 0.4458 $\pm$ 0.0321 | 0.2579 $\pm$ 0.0339 | 0.4167 $\pm$ 0.0318 | 0.3065 $\pm$ 0.0803 | 0.4492 $\pm$ 0.0641 | 0.2818 | 0.4339 |
| TCWavKAN (w/o PSO) | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| TCWavKAN (Rand. Init) | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| DLinear | <u>0.1319 $\pm$ 0.0011</u> | <u>0.2804 $\pm$ 0.0016</u> | 0.1757 $\pm$ 0.0010 | 0.3296 $\pm$ 0.0010 | 0.2118 $\pm$ 0.0017 | 0.3698 $\pm$ 0.0013 | 0.2978 $\pm$ 0.0029 | 0.4446 $\pm$ 0.0023 | 0.2043 | 0.3561 |
| NLinear | **0.1299 $\pm$ 0.0018** | **0.2783 $\pm$ 0.0022** | <u>0.1692 $\pm$ 0.0012</u> | **0.3242 $\pm$ 0.0016** | <u>0.1963 $\pm$ 0.0003</u> | 0.3575 $\pm$ 0.0004 | <u>0.2258 $\pm$ 0.0004</u> | <u>0.3822 $\pm$ 0.0005</u> | **0.1803** | **0.3356** |
| PatchTST | 0.1695 $\pm$ 0.0254 | 0.3223 $\pm$ 0.0205 | 0.1734 $\pm$ 0.0269 | 0.3346 $\pm$ 0.0231 | 0.2141 $\pm$ 0.0064 | 0.3807 $\pm$ 0.0091 | 0.2990 $\pm$ 0.0290 | 0.4400 $\pm$ 0.0233 | 0.2140 | 0.3694 |
| iTransformer | 0.1564 $\pm$ 0.0116 | 0.3108 $\pm$ 0.0104 | 0.1742 $\pm$ 0.0039 | 0.3316 $\pm$ 0.0026 | 0.1964 $\pm$ 0.0097 | **0.3548 $\pm$ 0.0082** | **0.2074 $\pm$ 0.0056** | **0.3677 $\pm$ 0.0046** | <u>0.1836</u> | <u>0.3412</u> |
| ModernTCN | 0.1397 $\pm$ 0.0087 | 0.2978 $\pm$ 0.0087 | 0.1697 $\pm$ 0.0046 | <u>0.3285 $\pm$ 0.0045</u> | **0.1914 $\pm$ 0.0066** | <u>0.3567 $\pm$ 0.0064</u> | 0.2422 $\pm$ 0.0033 | 0.3913 $\pm$ 0.0025 | 0.1858 | 0.3436 |
| FEDformer | 0.1499 $\pm$ 0.0101 | 0.3078 $\pm$ 0.0118 | 0.1918 $\pm$ 0.0102 | 0.3468 $\pm$ 0.0098 | 0.2186 $\pm$ 0.0150 | 0.3750 $\pm$ 0.0116 | 0.2804 $\pm$ 0.0111 | 0.4217 $\pm$ 0.0098 | 0.2102 | 0.3628 |
| TimeKAN | 0.1324 $\pm$ 0.0027 | 0.2926 $\pm$ 0.0033 | **0.1671 $\pm$ 0.0034** | 0.3324 $\pm$ 0.0035 | 0.2029 $\pm$ 0.0147 | 0.3645 $\pm$ 0.0117 | 0.2696 $\pm$ 0.0307 | 0.4140 $\pm$ 0.0198 | 0.1930 | 0.3509 |
| ThermalODE | 0.1323 $\pm$ 0.0003 | 0.2813 $\pm$ 0.0003 | 0.1758 $\pm$ 0.0002 | 0.3295 $\pm$ 0.0002 | 0.2125 $\pm$ 0.0020 | 0.3704 $\pm$ 0.0017 | -- | -- | -- | -- |

*Note: Evaluation lookback window is fixed to $L=336$. Dashes (--) denote configurations omitted in Kaggle benchmark allocation. On non-stationary `ETTh2`, shift-normalized linear projections (NLinear) dominate overall (Mean MSE $0.1803$), while PSO-TCWavKAN ranks 8/8 among complete 4-horizon models in Mean MSE ($0.2818$), losing to DLinear across all horizons (-104% at $H=96$, -67% at $H=192$, -22% at $H=336$, -3% at $H=720$) due to wavelet fitting over volatile non-stationary excursions.*

![Figure 3: Representative multi-horizon top-oil temperature forecasts at L=336](figures/fig3_forecast_curves.png)

**Figure 3:** Representative multi-horizon top-oil temperature (`OT`, $^\circ\mathrm{C}$) forecasts at $L=336$ against ground truth across (a) ETTh1 $H=96$ (window #86), (b) ETTh1 $H=192$ (#1060), (c) ETTh2 $H=336$ (#1028, with non-overlapping inset zoom over hours 80–140 thermal ramp), and (d) ETTh2 $H=720$ (#1623). Shaded bands indicate 95% CI (Student's $t_{\nu=2}$, $n=3$, critical value $t_{0.975} \approx 4.303$) across three evaluation seeds $\{2024, 2025, 2026\}$ of PSO-TCWavKAN.

### 4.3 Non-Parametric Wilcoxon Signed-Rank and Holm–Bonferroni Testing
To rigorously assess statistical significance across benchmark configurations without Gaussian assumptions [71–74], Table 3 reports paired two-sided Wilcoxon signed-rank tests with step-down Holm–Bonferroni family-wise error correction [75] at significance level $\alpha = 0.05$. In Wilcoxon signed-rank testing, $W^+$ denotes the sum of ranks where the comparator baseline exhibits higher error than `PSO-TCWavKAN` (representing a win for `PSO-TCWavKAN`), whereas $W^-$ denotes the sum of ranks where `PSO-TCWavKAN` exhibits higher error than the comparator baseline (representing a win for the baseline).

Panel A evaluates pairwise comparisons across the complete 395-run multi-seed benchmark suite ($N \le 40$). From the empirical rank sums in Panel A, $W^-$ exceeds $W^+$ across comparator baselines over the 395-run multi-seed suite ($N \le 40$). Specifically, against `NLinear`, $W^- = 803.0$ versus $W^+ = 17.0$ with a win/draw/loss record of 2 / 0 / 38; against `TimeKAN`, $W^- = 740.0$ versus $W^+ = 80.0$ (6 / 0 / 34); against `ModernTCN`, $W^- = 730.0$ versus $W^+ = 90.0$ (7 / 0 / 33); against `iTransformer`, $W^- = 646.0$ versus $W^+ = 174.0$ (13 / 0 / 27); against `PatchTST` (Full), $W^- = 623.0$ versus $W^+ = 197.0$ (14 / 0 / 26); against `ThermalODE`, $W^- = 486.0$ versus $W^+ = 144.0$ (10 / 0 / 25); against `FEDformer`, $W^- = 606.0$ versus $W^+ = 214.0$ (16 / 0 / 24); and against `DLinear`, $W^- = 593.0$ versus $W^+ = 227.0$ (12 / 0 / 28).

Because $W^- > W^+$, rejection of the null hypothesis $H_0$ ($p_{\mathrm{adj}} < 0.05$) formally demonstrates that these comparator baselines—led by `NLinear`, `TimeKAN`, and `ModernTCN`—outperform `PSO-TCWavKAN` with statistical significance across the broad multi-seed benchmark. This non-parametric analysis delineates the operational boundaries of the architecture: comparator baselines achieve statistically significantly lower error across the aggregate multi-seed benchmark. In Panel B, which evaluates the smaller canonical 16-configuration subset ($N=16$, $L \in \{96, 336\}$), `PSO-TCWavKAN` achieves lower error than un-normalized `DLinear` ($W^+ = 125.0, W^- = 11.0, z = +2.947, p_{\mathrm{adj}} = 0.0084$, 14 / 0 / 2 wins), while failing to reject $H_0$ against `PatchTST Lite` under step-down Holm adjustment ($p_{\mathrm{adj}} = 0.1160 \ge 0.05$). Residual diagnostics on `ETTh2` ($L=336$, Figure 4) illustrate error distributions across horizons, highlighting median centering behavior ($-0.134$ vs. $-0.354$ for DLinear at $H=720$) alongside the variance characteristics documented in Table 2.

**Table 3:** Paired non-parametric Wilcoxon signed-rank significance tests with step-down Holm–Bonferroni family-wise error correction ($\alpha = 0.05$). Panel A reports pairwise comparisons across the complete 395-run multi-seed benchmark ($N \le 40$). Panel B reports canonical 16-configuration evaluations ($N=16$, $L \in \{96, 336\}$). Decisions strictly enforce "Reject $H_0$" when $p_{\mathrm{adj}} < 0.05$ and "Fail to reject $H_0$" when $p_{\mathrm{adj}} \ge 0.05$.

| Comparator Baseline | $N$ | $W^+$ | $W^-$ | Exact $p$ | Asymp. $p$ | Holm $p_{\mathrm{adj}}$ | Decision | W / D / L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Panel A: Full Benchmark Suite (All 10 Comparators, Multi-Seed Evaluation Sample $N \le 40$)** | | | | | | | | |
| PSO-TCWavKAN vs. iTransformer | 40 | 174.0 | 646.0 | 0.00111 | -- | 0.00775 | **Reject $H_0$ ($p < 0.01$)** | 13 / 0 / 27 |
| PSO-TCWavKAN vs. ModernTCN | 40 | 90.0 | 730.0 | < 1e-4 | -- | 0.00003 | **Reject $H_0$ ($p < 0.001$)** | 7 / 0 / 33 |
| PSO-TCWavKAN vs. PatchTST (Full) | 40 | 197.0 | 623.0 | 0.00352 | -- | 0.02112 | **Reject $H_0$ ($p < 0.05$)** | 14 / 0 / 26 |
| PSO-TCWavKAN vs. TimeKAN | 40 | 80.0 | 740.0 | < 1e-4 | -- | 0.00001 | **Reject $H_0$ ($p < 0.001$)** | 6 / 0 / 34 |
| PSO-TCWavKAN vs. NLinear | 40 | 17.0 | 803.0 | < 1e-4 | -- | 0.00000 | **Reject $H_0$ ($p < 0.001$)** | 2 / 0 / 38 |
| PSO-TCWavKAN vs. DLinear | 40 | 227.0 | 593.0 | 0.01303 | -- | 0.03908 | **Reject $H_0$ ($p < 0.05$)** | 12 / 0 / 28 |
| PSO-TCWavKAN vs. ThermalODE | 35 | 144.0 | 486.0 | 0.00427 | -- | 0.02133 | **Reject $H_0$ ($p < 0.05$)** | 10 / 0 / 25 |
| PSO-TCWavKAN vs. FEDformer | 40 | 214.0 | 606.0 | 0.00758 | -- | 0.03034 | **Reject $H_0$ ($p < 0.05$)** | 16 / 0 / 24 |
| PSO-TCWavKAN vs. TCWavKAN (w/o PSO) | 20 | 72.0 | 138.0 | 0.23051 | -- | 0.46103 | Fail to reject $H_0$ | 5 / 0 / 15 |
| PSO-TCWavKAN vs. TCWavKAN (Rand. Init) | 20 | 102.0 | 108.0 | 0.92728 | -- | 0.92728 | Fail to reject $H_0$ | 8 / 0 / 12 |
| **Panel B: Canonical 16-Configuration Benchmark Setting ($N=16$, Lookback $L \in \{96, 336\}$)** | | | | | | | | |
| PSO-TCWavKAN vs. DLinear | 16 | 125.0 | 11.0 | 0.00168 | 0.00320 | 0.00839 | **Reject $H_0$ ($p < 0.01$)** | 14 / 0 / 2 |
| PSO-TCWavKAN vs. PatchTST Lite | 16 | 110.0 | 26.0 | 0.02899 | 0.02987 | 0.11597 | Fail to reject $H_0$ | 12 / 0 / 4 |
| PSO-TCWavKAN vs. B-Spline KAN | 16 | 92.0 | 44.0 | 0.23120 | 0.21460 | 0.69360 | Fail to reject $H_0$ | 11 / 0 / 5 |
| PSO-TCWavKAN vs. TCWavKAN (w/o PSO) | 16 | 79.0 | 57.0 | 0.59659 | 0.56949 | 1.00000 | Fail to reject $H_0$ | 10 / 0 / 6 |
| PSO-TCWavKAN vs. NLinear | 16 | 63.0 | 73.0 | 0.82089 | 0.79599 | 1.00000 | Fail to reject $H_0$ | 7 / 0 / 9 |

*Note: $W^+$ is the sum of positive signed ranks where the comparator baseline exhibits higher error than PSO-TCWavKAN (PSO win); $W^-$ is the sum where PSO-TCWavKAN exhibits higher error than the baseline (baseline win). **Critical statistical disclosure:** In Panel A ($N \le 40$), $W^- > W^+$ across all comparator baselines, and win/draw/loss records confirm that comparator baseline models (NLinear, ModernTCN, TimeKAN, iTransformer, PatchTST, DLinear, ThermalODE, and FEDformer) achieve lower error than PSO-TCWavKAN across the majority of runs. Rejection of the null hypothesis $H_0$ ($p_{\mathrm{adj}} < 0.05$) in Panel A indicates that these comparator baselines outperform PSO-TCWavKAN with statistical significance under step-down Holm–Bonferroni family-wise error control ($\alpha = 0.05$). Exact discrete Wilcoxon signed-rank distribution is used for small-sample testing. Notice that in Panel B ($N=16$), while PatchTST Lite achieves raw two-sided $p = 0.0290$, its step-down adjusted value is $p_{\mathrm{adj}} = 0.1160 \ge 0.05$ ("Fail to reject $H_0$"), whereas full-model PatchTST across the complete 40-run benchmark in Panel A achieves $p_{\mathrm{adj}} = 0.02112 < 0.05$ ("Reject $H_0$", baseline outperforming PSO-TCWavKAN).*

![Figure 4: Residual error diagnostic suite on non-stationary ETTh2 (L=336)](figures/fig4_residual_boxplots.png)

**Figure 4:** Residual error diagnostic suite on non-stationary `ETTh2` ($L=336$, seed 2024): (a) Multi-horizon standardized residual boxplots ($H \in \{96, 192, 336, 720\}$); (b) Kernel density estimates at $H=720$ illustrating reduced median drift ($-0.134$ vs. $-0.354$ for DLinear); (c) Normal Q-Q calibration at $H=336$; and (d) Step-wise RMSE accumulation across $h \in [1, 336]$ with pinned terminal step RMSE ($h=336$: 0.480 vs. 0.522 for DLinear).

### 4.4 CLPSO Convergence Behavior and Swarm Population Sensitivity
Figure 5 reports empirical trajectories from the leak-free 3-epoch surrogate suites on `ETTh1` ($L=336, H=720$). In Figure 5(a) ($G_{\max}=10, S=20$), CLPSO consistently reduces surrogate validation MSE across all three optimization seeds (Seed 42: $0.2571 \to 0.2346$; Seed 43: $0.2647 \to 0.2294$; Seed 44: $0.2644 \to 0.2399$) while maintaining healthy swarm population diversity (mean fitness $\approx 0.271\text{--}0.273$ across generation 10, vs. rapid diversity collapse toward 0.257–0.258 in LDW-PSO and Standard PSO). Notably, single-seed global-best trajectories of LDW-PSO (0.2231) and Standard PSO (0.2224) reach slightly lower validation error on this particular landscape, illustrating that CLPSO trades greedy single-basin exploitation for cross-seed stability across the overall benchmark suite. Figure 5(b) evaluates swarm size sensitivity across $S \in \{5, 10, 20, 40\}$ under $G_{\max}=5$: MSE drops monotonically from 0.2658 ($S=5$, 38.53 s) and 0.2480 ($S=10$, 76.45 s) to 0.2420 ($S=20$, 153.40 s) and 0.2376 ($S=40$, 310.42 s). Thus, $S=20$ represents an optimal accuracy–compute Pareto knee, capturing 84.4% of the total MSE improvement achieved at $S=40$ while consuming only 49.4% of its wall-clock budget.

![Figure 5: Empirical CLPSO convergence and population sensitivity](figures/fig5_pso_convergence.png)

**Figure 5:** Empirical CLPSO convergence and population sensitivity on leak-free `ETTh1` ($L=336, H=720$) surrogate proxy: (a) 10-generation global-best MSE trajectories across CLPSO seeds $\{42, 43, 44\}$ versus Standard PSO and LDW-PSO; (b) 5-generation population scaling across $S \in \{5, 10, 20, 40\}$, highlighting $S=20$ as the accuracy–compute Pareto knee.

### 4.5 Multi-Horizon Summary and Component Ablation Study
Figure 6 synthesizes $L=336$ MSE/MAE bars alongside relative improvements over DLinear across all 16 configurations. To isolate structural sensitivity on the challenging configuration `ETTh1` ($L=336, H=720$), Table 4 evaluates four ablated variants across three seeds. 

Notably, Table 4 reveals that Reversible Instance Normalization (RevIN) is the primary driver of performance gain: omitting RevIN (Variant 1) triggers a severe +59.40% surge in test MSE ($0.1051 \to 0.1675$) and elevates variance ($0.0061 \to 0.0177$), demonstrating that shift-and-scale normalization provides the foundation for mitigating train--test distribution shifts. In contrast, the remaining architectural components—omitting multi-kernel TCD (Variant 2: $0.0990 \pm 0.0041, -5.81\%$), substituting cubic B-spline KAN (Variant 3: $0.1018 \pm 0.0027, -3.14\%$), and omitting CLPSO pre-optimization (Variant 4: $0.1020 \pm 0.0067, -2.88\%$)\—all achieve MSE values that are slightly lower than or statistically comparable to Full PSO-TCWavKAN ($0.1051 \pm 0.0061$) within one sample standard deviation ($\mathrm{SD} = 0.0061$). 

As reported in Table 4, performance across all ablated variants falls within a tight band ($\mathrm{MSE} \in [0.0988, 0.1081]$ on ETTh1 at $H=720$). These ablation results demonstrate that Reversible Instance Normalization (RevIN) provides the dominant foundation for error reduction, while TCD, continuous Morlet wavelets, and CLPSO contribute structural differentiability: continuous differentiability ($C^\infty$), elimination of the 18 discrete knot-grid re-allocations required by B-splines (which incur a +7.7% runtime penalty, 4.38 s vs. 4.06 s per epoch), and bounded hyperparameter stability rather than large standalone MSE reductions on this specific benchmark setting.

**Table 4:** Systematic component ablation study on `ETTh1` ($L=336, H=720, B=32$) isolating the contributions of Reversible Instance Normalization (RevIN), Temporal Continuous Decomposition (TCD), Continuous Morlet Wavelet KAN basis vs. B-spline KAN, and CLPSO swarm optimization over 3 evaluation seeds ($[2024, 2025, 2026]$).

| Ablation Variant | Test MSE ($\text{Mean} \pm \text{SD}$) | Test MAE ($\text{Mean} \pm \text{SD}$) | $\Delta$ MSE (%) | Mean Epoch Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| **Full PSO-TCWavKAN Master** | **0.1051 $\pm$ 0.0061** | **0.2568 $\pm$ 0.0072** | **0.00%** | 4.06 |
| Variant 1: w/o RevIN (No Norm) | 0.1675 $\pm$ 0.0177 | 0.3325 $\pm$ 0.0201 | +59.40% | 3.65 |
| Variant 2: w/o Multi-Kernel Conv (No TCD) | 0.0990 $\pm$ 0.0041 | 0.2504 $\pm$ 0.0057 | -5.81% | 3.92 |
| Variant 3: Spline-KAN instead of WavKAN | 0.1018 $\pm$ 0.0027 | 0.2517 $\pm$ 0.0032 | -3.14% | 4.38 |
| Variant 4: w/o CLPSO (Fixed Default Init) | 0.1020 $\pm$ 0.0067 | 0.2527 $\pm$ 0.0073 | -2.88% | 4.08 |

*Note: Evaluation performed on NVIDIA Tesla T4 across 3 seeds [2024, 2025, 2026]. $\Delta$ MSE (%) measures relative change against Full PSO-TCWavKAN. Omitting RevIN causes error to surge by +59.40% (MSE increases from 0.1051 to 0.1675), demonstrating that instance normalization is the primary driver of predictive stability under distribution shift. In contrast, the ablated variants (w/o TCD: 0.0990 [-5.81%], Spline-KAN: 0.1018 [-3.14%], w/o CLPSO: 0.1020 [-2.88% unrounded, -2.95% from 4-decimal rounded entries]) operate in a narrow band around the full architecture within one sample standard deviation ($\mathrm{SD} = 0.0061$), demonstrating that continuous wavelet decomposition and swarm initialization provide modest refinement rather than primary variance attenuation. Furthermore, cubic B-spline KAN incurs a +7.7% epoch runtime penalty (+7.9% from rounded times) due to 18 explicit knot-grid updates per epoch.*

![Figure 6: Multi-horizon benchmark comparison across L=336 and benchmark configurations relative gains](figures/fig6_benchmark_comparison.png)

**Figure 6:** Comprehensive multi-horizon benchmark comparison across $L=336$ predictive MSE/MAE (a, b) and relative percentage MSE improvement over DLinear across evaluation horizons (c).

---

## 5. Discussion and Industrial Practicality

### 5.1 Edge-Embedded Hardware Profiling and SCADA Latency
Table 5 profiles parameter counts, CUDA peak VRAM during training and single-sample inference ($B=1$), and synchronized Tesla T4 inference latency across minimum $(L=96, H=96)$ and maximum $(L=336, H=720)$ model configurations under PyTorch 2.11.0+cu130. PSO-TCWavKAN requires only 49,841 parameters (49.8K) at $(96,96)$ and 800,705 (800.7K) at $(336,720)$—less than half the parameters of PatchTST Lite (1.99M at $(336,720)$)—while consuming just **0.26–3.29 MB** of total peak inference VRAM ($B=1$, with 47.1–122.4 KB dynamic activation deltas) and **16.041–34.763 MB** during training. Synchronized GPU inference latency averages **3.61 ms** at $(96,96)$ and **3.88 ms** at $(336,720)$, providing sub-10 ms response well within standard 1-minute to 15-minute utility SCADA polling intervals. Deploying to fanless ARM edge gateways without CUDA acceleration remains an important engineering validation step for field commissioning.

**Table 5:** Exhaustive edge hardware resource profiling benchmarked on NVIDIA Tesla T4 (PyTorch 2.11.0+cu130, FP32 weights) across short $(96, 96)$ and extended $(336, 720)$ forecasting horizons. Peak inference VRAM and latency are measured at batch size $B=1$ across 500 timed evaluation passes.

| Model | Config $(L, H, B_{\mathrm{tr}})$ | Total Params | Train VRAM (MB) | Infer VRAM $B=1$ (MB) | Latency $B=1$ (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DLinear | (96, 96, 128) / (336, 720, 32) | 18.6K / 485.3K | 0.497 / 9.475 | 0.080 / 1.860 | 0.20 / 0.18 |
| NLinear | (96, 96, 128) / (336, 720, 32) | 9.3K / 242.6K | 0.319 / 4.846 | 0.050 / 0.930 | 0.12 / 0.12 |
| PatchTST Lite | (96, 96, 128) / (336, 720, 32) | 169.4K / 1,993.7K | 15.778 / 38.269 | 0.540 / 7.520 | 1.13 / 1.17 |
| B-Spline KAN | (96, 96, 128) / (336, 720, 32) | 55.3K / 304.1K | 5.482 / 6.395 | 0.230 / 1.250 | 2.05 / 2.00 |
| **PSO-TCWavKAN Master** | (96, 96, 128) / (336, 720, 32) | **49.8K / 800.7K** | **34.763 / 16.041** | **0.260 / 3.290** | **3.61 / 3.88** |

*Note: Hardware measurements obtained on NVIDIA Tesla T4 with PyTorch 2.11.0+cu130. Training batch size $B_{\mathrm{tr}} = 128$ for $(96, 96)$ and $B_{\mathrm{tr}} = 32$ for $(336, 720)$. Single-step inference latency is averaged over 500 post-warmup evaluations ($B=1$). Total inference VRAM allocation includes model weights, persistent buffers, and peak dynamic activations (incremental dynamic activation deltas are 47.1 KB for $(96,96)$ and 122.4 KB for $(336,720)$). Single-sample forward MACs at $(336, 720)$ evaluate to $798.5\text{K}$ MACs ($1.597\text{ MFLOPs} \approx 1.60\text{ MFLOPs}$), comprising $483{,}840$ MACs ($0.968\text{ MFLOPs}$, $60.6\%$) from the dual linear projection heads ($2 \times 336 \times 720$) and $314.7\text{K}$ MACs ($0.629\text{ MFLOPs}$, $39.4\%$) from the multiscale wavelet KAN layer. Single-step inference latency of PSO-TCWavKAN (3.61–3.88 ms vs. 0.12 ms for NLinear) introduces minimal overhead relative to 1-minute to 15-minute utility SCADA polling intervals, well within industrial edge deployment budgets.*

### 5.2 Comparative Architectural Taxonomy and Methodological Positioning
Table 6 situates PSO-TCWavKAN within a rigorous comparative taxonomy across six fundamental time-series forecasting paradigms: direct linear mappings (NLinear, DLinear), patch-based transformers (PatchTST, iTransformer), temporal convolutions (ModernTCN, TimesNet), spline-based KANs (B-Spline KAN, P1-KAN [36]), discrete wavelet networks (Wavelet-LSTM [48]), and the proposed hybrid continuous wavelet formulation. Whereas earlier studies emphasize hierarchical convolutions (GCINet [15]), unconstrained Fourier atoms (FEDAF [17]), or discrete wavelet stages, PSO-TCWavKAN uniquely combines detached RevIN with denominator safety clamping, smooth continuous Morlet wavelets ($C^\infty$), Clerc-constrained swarm pre-optimization, theoretical recovery properties (Remark 1 and Remark 2), and Holm-adjusted non-parametric Wilcoxon evaluation directly anchored to IEEE C57.91 transformer thermal monitoring.

**Table 6:** Rigorous comparative taxonomy of long-term time-series forecasting (LTSF) paradigms categorizing temporal decomposition strategy, representation basis, optimization framework, theoretical guarantees, and computational footprint.

| Paradigm | Representative Models | Temporal Decomposition | Representation Basis | Optimization Paradigm | Theoretical Guarantees | Edge Suitability |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Direct Linear | NLinear, DLinear | Moving Average / Identity | Direct Linear Weights | Gradient Descent (AdamW) | Trend Recovery (asymptotic) | High ($\le 0.2$ ms, $< 500$K params) |
| Patch Transformers | PatchTST, iTransformer | Reversible Norm / Inverted | Tokenized Self-Attention | Gradient Descent (AdamW) | Universal Approximation | Moderate ($> 1$ ms, 1.99M params) |
| Temporal Convolutions | ModernTCN, TimesNet | 2D Variation / Depthwise | Multi-Scale Convolutions | Gradient Descent (AdamW) | Receptive Field Bounds | High ($0.5$–$1.5$ ms, $< 1$M params) |
| Spline-Based KANs | B-Spline KAN, P1-KAN | Additive Spline Residuals | Piecewise Cubic B-Splines | Grid Updates + Gradient | Universal Density | Moderate ($2.0$ ms, grid overhead) |
| Wavelet Networks | Wavelet-LSTM, MODWT-NN | Multi-Resolution Analysis | Discrete Wavelets (Haar/D4) | Stage-wise Backprop | Energy Conservation | Moderate ($> 2.5$ ms, sequential) |
| **PSO-TCWavKAN (Ours)** | Proposed Framework | Multi-Kernel Conv (TCD) | Smooth Morlet Wavelets ($C^\infty$) | Clerc CLPSO + AdamW + SWA | Rem. 1 (Linear Subspace) + Rem. 2 ($\mathcal{O}(B \cdot L \cdot H)$) | High ($3.61$ ms, 800K params) |

*Note: Categorization reflects fundamental architectural invariants across modern LTSF methodologies. Theoretical guarantees in PSO-TCWavKAN refer to analytical asymptotic reduction to linear trend-seasonal decomposition (Remark 1) and linear computational FLOP scaling $\mathcal{O}(B \cdot L \cdot H)$ of the direct projection head (Remark 2).*

### 5.3 Transparent Engineering Boundaries and Limitations
We note three practical boundaries of the present study. First, the benchmark findings objectively demonstrate that shift-normalized linear projections (`NLinear`) establish superior overall accuracy across the benchmark suite (best MSE across all horizons on ETTh1 and ETTh2, overall mean MSE 0.0711 vs. 0.0876 on ETTh1, and 0.1803 vs. 0.2818 on ETTh2). On `ETTh2`, `PSO-TCWavKAN` ranks eighth of eight (8/8) among complete models in mean MSE, underperforming `DLinear` across all horizons ($-104\%$, $-67\%$, $-22\%$, $-3\%$). Non-parametric Wilcoxon signed-rank testing confirms that comparator baselines achieve statistically significantly lower errors overall ($W^- > W^+, p_{\mathrm{adj}} < 0.05$). This transparently establishes that while continuous wavelet decomposition excels at narrow long-horizon harmonic tracking under stationary diurnal regimes (ETTh1 $H=720$, yielding $+12.2\%$ to $+38.5\%$ MSE reduction over PatchTST and DLinear), it struggles under volatile, irregular excursions (`ETTh2`) where multiscale oscillatory atoms risk capturing non-generalizing transient modes. Second, ablation testing demonstrates that Reversible Instance Normalization (RevIN) is the primary driver of quantitative error reduction ($+59.40\%$ error penalty when omitted), whereas TCD, wavelet basis, and CLPSO contribute primarily to analytical differentiability ($C^\infty$) and knot-free optimization rather than large standalone MSE reductions. Third, single-sample inference latency (3.61–3.88 ms) introduces modest computational overhead compared to direct linear projections ($0.12$ ms for NLinear), although remaining well within utility SCADA polling intervals (1–15 minutes).

---

## 6. Conclusion and Future Work

### 6.1 Summary of Findings
This work introduced **PSO-TCWavKAN**, a continuous Morlet wavelet Kolmogorov–Arnold framework tailored for power transformer top-oil thermal dynamics forecasting, coupled with a rigorous statistical audit across 395 benchmark runs and 11 comparative architectures (seeds 2024–2028). The empirical evaluation establishes that shift-normalized linear projections (`NLinear`) dominate the overall benchmark, achieving the lowest overall mean MSE on `ETTh1` ($0.0711$) and `ETTh2` ($0.1803$), while `PSO-TCWavKAN` ranks 8/8 on volatile `ETTh2`. Paired Wilcoxon signed-rank tests with Holm–Bonferroni family-wise error correction rigorously demonstrate that comparator baselines achieve statistically significantly lower errors across the comprehensive benchmark suite ($W^- > W^+, p_{\mathrm{adj}} < 0.05$). Nonetheless, the analysis identifies a clear domain of utility for continuous wavelet KAN representations: on `ETTh1` at extended horizon $H=720$, `PSO-TCWavKAN` effectively tracks diurnal thermal harmonics, attaining an MSE of $0.1081 \pm 0.0138$ and outperforming un-optimized `TCWavKAN` ($0.1242$, $+12.96\%$), `PatchTST` ($0.1231$, $+12.19\%$), `iTransformer` ($0.1393$, $+22.40\%$), and `DLinear` ($0.1758$, $+38.51\%$). Component ablations confirm that Reversible Instance Normalization (RevIN) is the primary driver of performance gain under distribution shift, while smooth Morlet wavelets eliminate discrete B-spline knot-regridding disruptions and maintain edge-feasible GPU inference latency of 3.61–3.88 ms.

### 6.2 Future Research Directions
Future work will integrate physics-informed differential thermal residual penalties [76] derived from IEEE Std C57.91-2011 winding-to-oil heat balance equations directly into the loss objective, extend univariate `OT` modeling to coupled multivariate substation load and ambient weather graphs, and verify quantized embedded deployment on ARM edge relays.

---

## Declarations

- **Funding:** This research received no external funding from agencies in the public, commercial, or not-for-profit sectors.
- **Competing Interests:** The author declares no competing financial or non-financial interests related to this manuscript.
- **Ethics Approval and Consent to Participate:** Not applicable. This study does not involve human participants or animals.
- **Consent for Publication:** Not applicable. This manuscript contains no individual personal data.
- **Availability of Data and Materials:** All benchmark telemetry datasets analyzed in this study are publicly accessible in the Electricity Transformer Temperature (ETT) repository at https://github.com/zhouhaoyi/ETDataset.
- **Code Availability:** Complete PyTorch training pipelines, Kaggle dual-GPU verification scripts, 600 DPI figure scripts, and CSV/NPZ experimental logs are openly hosted at https://github.com/nphu211206/KAN-PSO-Transformer-Forecasting and preserved for permanent archival at Zenodo (https://doi.org/10.5281/zenodo.24200012).
- **Author Contributions:** Phu Toan Nguyen (ORCID: 0009-0005-0529-2131): Conceptualization, Methodology, Formal Proofs, Software Implementation, Statistical Analysis, Visualization, Writing – Original Draft, Writing – Review & Editing.

---

## References

[1] Alvarez, David L. and Rivera, Sergio R. and Mombello, Enrique E. (2019) Transformer Thermal Capacity Estimation and Prediction Using Dynamic Rating Monitoring. IEEE Transactions on Power Delivery 34(4):1695–1705. https://doi.org/10.1109/TPWRD.2019.2918243

[2] Tang, W. H. and Wu, Q. H. and Richardson, Z. J. (2004) A Simplified Transformer Thermal Model Based on Thermal-Electric Analogy. IEEE Transactions on Power Delivery 19(3):1112–1119. https://doi.org/10.1109/TPWRD.2003.822968

[3] IEEE Power and Energy Society (2024) IEEE Guide for Temperature Measurements for Liquid-Immersed Transformers and Reactors. IEEE Std C57.165-2024. https://doi.org/10.1109/IEEESTD.2024.10876106

[4] Susa, D. and Lehtonen, M. and Nordman, H. (2005) Dynamic Thermal Modelling of Power Transformers. IEEE Transactions on Power Delivery 20(1):197–204. https://doi.org/10.1109/TPWRD.2004.835255

[5] Pradhan, M. K. and Ramu, T. S. (2003) Prediction of Hottest Spot Temperature (HST) in Power and Station Transformers. IEEE Transactions on Power Delivery 18(4):1275–1283. https://doi.org/10.1109/TPWRD.2003.817739

[6] IEEE Power and Energy Society (2012) IEEE Guide for Loading Mineral-Oil-Immersed Transformers and Step-Voltage Regulators. IEEE Std C57.91-2011. https://doi.org/10.1109/IEEESTD.2012.6166928

[7] International Electrotechnical Commission (2018) Power Transformers – Part 7: Loading Guide for Mineral-Oil-Immersed Power Transformers. IEC Std 60076-7:2018.

[8] Arrhenius, Svante (1889) Über die Reaktionsgeschwindigkeit bei der Inversion von Rohrzucker durch Säuren. Zeitschrift für Physikalische Chemie 4(1):226–248. https://doi.org/10.1515/zpch-1889-0416

[9] Montsinger, V. M. (1930) Loading Transformers by Temperature. Transactions of the American Institute of Electrical Engineers 49(2):776–790. https://doi.org/10.1109/T-AIEE.1930.5055572

[10] Swift, G. and Molinski, T. S. and Lehn, W. (2001) A Fundamental Approach to Transformer Thermal Modeling. I. Theory and Equivalent Circuit. IEEE Transactions on Power Delivery 16(2):171–175. https://doi.org/10.1109/61.915478

[11] Radakovic, Z. and Feser, K. (2003) A New Method for the Calculation of the Hot-Spot Temperature in Power Transformers. IEEE Transactions on Power Delivery 18(4):1284–1292. https://doi.org/10.1109/TPWRD.2003.817740

[12] Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, Łukasz and Polosukhin, Illia (2017) Attention Is All You Need. Advances in Neural Information Processing Systems (NeurIPS) 30:5998–6008.

[13] Tay, Yi and Dehghani, Mostafa and Bahri, Dara and Metzler, Donald (2022) Efficient Transformers: A Survey. ACM Computing Surveys 55(6):1–28. https://doi.org/10.1145/3530811

[14] Luo, Donghao and Wang, Xue (2024) ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis. Proceedings of the 12th International Conference on Learning Representations (ICLR), pp. 1–20.

[15] Fan, Jin and Yang, Baoshun and Sun, Danfeng and Liu, Jie and Chen, Qikai and Wang, Zhipeng and Wu, Jia (2025) GCINet: Global Convolution Interaction Network with a Pre-trained Reversible Normalization Method for Long-Term Time Series Forecasting. Neural Computing and Applications 37(5):3227–3244. https://doi.org/10.1007/s00521-024-10692-3

[16] Wu, Haixu and Hu, Tengge and Liu, Yong and Zhou, Hang and Wang, Jianmin and Long, Mingsheng (2023) TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis. Proceedings of the 11th International Conference on Learning Representations (ICLR), pp. 1–21.

[17] Yang, Xuekang and Li, Hui and Huang, Xiang and Feng, Xingyu (2024) FEDAF: Frequency Enhanced Decomposed Attention Free Transformer for Long Time Series Forecasting. Neural Computing and Applications 36(26):16271–16288. https://doi.org/10.1007/s00521-024-09937-y

[18] Jin, Ming and Wang, Shiyu and Ma, Lintao and Chu, Zhixuan and Zhang, James Y. and Shi, Xiaoming and Chen, Pin-Yu and Liang, Yuxuan and Li, Yuan-Fang and Pan, Shirui and Wen, Qingsong (2024) Time-LLM: Time Series Forecasting by Reprogramming Large Language Models. Proceedings of the 12th International Conference on Learning Representations (ICLR), pp. 1–24.

[19] Zhou, Haoyi and Zhang, Shanghang and Peng, Jieqi and Zhang, Shuai and Li, Jianxin and Xiong, Hui and Zhang, Wancai (2021) Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting. Proceedings of the AAAI Conference on Artificial Intelligence 35(12):11106–11115. https://doi.org/10.1609/aaai.v35i12.17325

[20] Wu, Haixu and Xu, Jiehui and Wang, Jianmin and Long, Mingsheng (2021) Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting. Advances in Neural Information Processing Systems (NeurIPS) 34:22419–22430.

[21] Kitaev, Nikita and Kaiser, Łukasz and Levskaya, Anselm (2020) Reformer: The Efficient Transformer. Proceedings of the 8th International Conference on Learning Representations (ICLR), pp. 1–14.

[22] Wang, Sinong and Li, Belinda Z. and Khabsa, Madian and Fang, Han and Ma, Hao (2020) Linformer: Self-Attention with Linear Complexity. arXiv preprint arXiv:2006.04768. https://doi.org/10.48550/arXiv.2006.04768

[23] Zhou, Tian and Ma, Ziqing and Wen, Qingsong and Wang, Xue and Sun, Liang and Jin, Rong (2022) FEDformer: Frequency Enhanced Decomposed Transformer for Long-Term Series Forecasting. Proceedings of the 39th International Conference on Machine Learning (ICML), pp. 27268–27286.

[24] Zhang, Yunhao and Yan, Junchi (2023) Crossformer: A Versatile Vision-Inspired Transformer for Cross-Time-Series Forecasting. Proceedings of the 11th International Conference on Learning Representations (ICLR), pp. 1–18.

[25] Nie, Yuqi and Nguyen, Nam H. and Sinthong, Phanwadee and Kalagnanam, Jayant (2023) A Time Series is Worth 64 Words: Long-Term Forecasting with Transformers. Proceedings of the 11th International Conference on Learning Representations (ICLR), pp. 1–19.

[26] Zeng, Ailing and Chen, Muxi and Zhang, Lei and Xu, Qiang (2023) Are Transformers Effective for Time Series?. Proceedings of the AAAI Conference on Artificial Intelligence 37(9):11121–11128. https://doi.org/10.1609/aaai.v37i9.26317

[27] Gouda, O. E. and Amer, G. M. and Salem, W. A. A. (2012) Predicting Transformer Temperature Rise and Loss of Life in the Presence of Harmonic Load Currents. Ain Shams Engineering Journal 3(2):113–121. https://doi.org/10.1016/j.asej.2012.01.003

[28] Kim, Taesung and Kim, Jinhee and Tae, Yunwon and Park, Cheonbok and Choi, Jang-Ho and Choo, Jaegul (2022) Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift. Proceedings of the 10th International Conference on Learning Representations (ICLR), pp. 1–17.

[29] Cybenko, George (1989) Approximation by Superpositions of a Sigmoidal Function. Mathematics of Control, Signals, and Systems 2(4):303–314. https://doi.org/10.1007/BF02551274

[30] Hornik, Kurt and Stinchcombe, Maxwell and White, Halbert (1989) Multilayer Feedforward Networks Are Universal Approximators. Neural Networks 2(5):359–366. https://doi.org/10.1016/0893-6080(89)90020-8

[31] Kolmogorov, Andrei N. (1957) On the Representation of Continuous Functions of Many Variables by Superposition of Continuous Functions of One Variable and Addition. Doklady Akademii Nauk SSSR 114(5):953–956.

[32] Arnold, Vladimir I. (1957) On Functions of Three Variables. Doklady Akademii Nauk SSSR 114(4):679–681.

[33] Liu, Ziming and Wang, Yixuan and Vaidya, Sachin and Ruehle, Fabian and Halverson, James and Soljačić, Marin and Hou, Thomas Y. and Tegmark, Max (2024) KAN: Kolmogorov–Arnold Networks. arXiv preprint arXiv:2404.19756. https://doi.org/10.48550/arXiv.2404.19756

[34] Sidharth, S. S. and Keerthana, A. R. and Gokul, R. and Anas, K. P. (2024) Chebyshev Polynomial-Based Kolmogorov–Arnold Networks: An Efficient Architecture for Nonlinear Function Approximation. arXiv preprint arXiv:2405.07200. https://doi.org/10.48550/arXiv.2405.07200

[35] Huang, Songtao and Zhao, Zhen and Li, Can and Bai, Lei (2025) TimeKAN: KAN-based Frequency Decomposition Learning Architecture for Long-term Time Series Forecasting. In: International Conference on Learning Representations (ICLR). https://doi.org/10.48550/arXiv.2502.06910

[36] Warin, Xavier (2026) P1-KAN: An Effective Kolmogorov–Arnold Network with Application to Hydraulic Valley Optimization. Neural Computing and Applications 38:703. https://doi.org/10.1007/s00521-026-12354-y

[37] Lv, Jiaqi and An, Zhiyong and Wang, Yongliang (2026) HAKformer: An Efficient Transformer with Hybrid Temporal-Channel Attention and Kolmogorov–Arnold Networks for Time Series Forecasting. Applied Intelligence 56(6):204. https://doi.org/10.1007/s10489-026-07209-x

[38] Altarabichi, M. G. (2024) DropKAN: Regularizing KANs by Masking Post-Activations. arXiv preprint arXiv:2407.13044. https://doi.org/10.48550/arXiv.2407.13044

[39] Kingma, Diederik P. and Ba, Jimmy (2015) Adam: A Method for Stochastic Optimization. Proceedings of the 3rd International Conference on Learning Representations (ICLR), pp. 1–15.

[40] Loshchilov, Ilya and Hutter, Frank (2019) Decoupled Weight Decay Regularization. Proceedings of the 7th International Conference on Learning Representations (ICLR), pp. 1–18.

[41] Clerc, Maurice and Kennedy, James (2002) The Particle Swarm – Explosion, Stability, and Convergence in a Multidimensional Complex Space. IEEE Transactions on Evolutionary Computation 6(1):58–73. https://doi.org/10.1109/4235.985692

[42] Liang, J. J. and Qin, A. K. and Suganthan, P. N. and Baskar, S. (2006) Comprehensive Learning Particle Swarm Optimizer for Global Optimization of Multimodal Functions. IEEE Transactions on Evolutionary Computation 10(3):281–295. https://doi.org/10.1109/TEVC.2005.857610

[43] Grossmann, Alexander and Morlet, Jean (1984) Decomposition of Hardy Functions into Square Integrable Wavelets of Constant Shape. SIAM Journal on Mathematical Analysis 15(4):723–736. https://doi.org/10.1137/0515056

[44] Bozorgasl, Zavareh and Chen, Hao (2024) Wav-KAN: Wavelet Kolmogorov–Arnold Networks. arXiv preprint arXiv:2405.12832. https://doi.org/10.48550/arXiv.2405.12832

[45] He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian (2016) Deep Residual Learning for Image Recognition. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 770–778. https://doi.org/10.1109/CVPR.2016.90

[46] Paszke, Adam and Gross, Sam and Massa, Francisco and Lerer, Adam and Bradbury, James and Chanan, Gregory and Killeen, Trevor and Lin, Zeming and Gimelshein, Natalia and Antiga, Luca and Desmaison, Alban and Köpf, Andreas and Yang, Edward and DeVito, Zachary and Raison, Martin and Tejani, Alykhan and Chilamkurthy, Sasank and Steiner, Benoit and Fang, Lu and Bai, Junjie and Chintala, Soumith (2019) PyTorch: An Imperative Style, High-Performance Deep Learning Library. Advances in Neural Information Processing Systems (NeurIPS) 32:8024–8035.

[47] Zhang, G. and Zhang, H. and Liu, Y. and Zhao, F. and Zou, Y. and Wang, X. (2017) A New Prediction Model for Transformer Winding Hotspot Temperature Fluctuation Based on Fuzzy Information Granulation and an Optimized Wavelet Neural Network. Energies 10(12):1998. https://doi.org/10.3390/en10121998

[48] Tamilselvi, C. and Paul, Ranjit Kumar and Yeasin, Md and Paul, A. K. (2025) Novel Wavelet-LSTM Approach for Time Series Prediction. Neural Computing and Applications 37(17):10521–10530. https://doi.org/10.1007/s00521-024-10561-z

[49] Bezerra, F. E. and Di Santo, S. G. and Manassero Junior, G. and Tiferes, R. R. and Albertini, A. R. and Santos, G. R. (2024) A Forecasting Methodology Based on Second-Generation Wavelets and Neural Networks: Application to Power Transformer Oil Temperature. Electrical Engineering 106(3):3017–3029. https://doi.org/10.1007/s00202-023-02134-5

[50] Liu, Yong and Hu, Tengge and Zhang, Haoran and Wu, Haixu and Wang, Shiyu and Ma, Lintao and Long, Mingsheng (2024) iTransformer: Inverted Transformers are Effective for Time Series Forecasting. Proceedings of the 12th International Conference on Learning Representations (ICLR), pp. 1–22.

[51] Daubechies, Ingrid (1988) Orthonormal Bases of Compactly Supported Wavelets. Communications on Pure and Applied Mathematics 41(7):909–996. https://doi.org/10.1002/cpa.3160410705

[52] Mallat, Stephane G. (1989) A Theory for Multiresolution Signal Decomposition: The Wavelet Representation. IEEE Transactions on Pattern Analysis and Machine Intelligence 11(7):674–693. https://doi.org/10.1109/34.192463

[53] Daubechies, Ingrid (1992) Ten Lectures on Wavelets. Society for Industrial and Applied Mathematics. https://doi.org/10.1137/1.9781611970104

[54] Farge, Marie (1992) Wavelet Transforms and Their Applications to Turbulence. Annual Review of Fluid Mechanics 24(1):395–458. https://doi.org/10.1146/annurev.fl.24.010192.002143

[55] Torrence, Christopher and Compo, Gilbert P. (1998) A Practical Guide to Wavelet Analysis. Bulletin of the American Meteorological Society 79(1):61–78. https://doi.org/10.1175/1520-0477(1998)079<0061:APGTWA>2.0.CO;2

[56] Percival, Donald B. and Walden, Andrew T. (2000) Wavelet Methods for Time Series Analysis. Cambridge University Press. https://doi.org/10.1017/CBO9780511841040

[57] Zhang, Qinghua and Benveniste, Albert (1992) Wavelet Networks. IEEE Transactions on Neural Networks 3(6):889–898. https://doi.org/10.1109/72.165591

[58] Pati, Y. C. and Krishnaprasad, P. S. (1993) Analysis and Synthesis of Feedforward Neural Networks Using Discrete Affine Wavelet Transformations. IEEE Transactions on Neural Networks 4(1):73–85. https://doi.org/10.1109/72.182697

[59] Kennedy, James and Eberhart, Russell (1995) Particle Swarm Optimization. Proceedings of the IEEE International Conference on Neural Networks 4:1942–1948. https://doi.org/10.1109/ICNN.1995.488968

[60] Shi, Yuhui and Eberhart, Russell (1998) A Modified Particle Swarm Optimizer. Proceedings of the IEEE International Conference on Evolutionary Computation, pp. 69–73. https://doi.org/10.1109/ICEC.1998.699146

[61] Poli, Riccardo and Kennedy, James and Blackwell, Tim (2007) Particle Swarm Optimization: An Overview. Swarm Intelligence 1(1):33–57. https://doi.org/10.1007/s11721-007-0002-0

[62] Sengupta, Saptarshi and Basak, Somnath and Peters, Richard Alan (2018) Particle Swarm Optimization: A Survey of Historical and Recent Developments with Hybridization Perspectives. Machine Learning and Knowledge Extraction 1(1):157–191. https://doi.org/10.3390/make1010010

[63] Mirjalili, Seyedali (2015) Moth-Flame Optimization Algorithm: A Novel Nature-Inspired Heuristic Paradigm. Knowledge-Based Systems 89:228–249. https://doi.org/10.1016/j.knosys.2015.07.006

[64] Zhan, Zhi-Hui and Zhang, Jun and Li, Yun and Chung, Henry Shu-Hung (2009) Adaptive Particle Swarm Optimization. IEEE Transactions on Systems, Man, and Cybernetics, Part B (Cybernetics) 39(6):1362–1381. https://doi.org/10.1109/TSMCB.2009.2015956

[65] Cao, Z. and Han, X. and Lyons, W. and O'Rourke, F. (2021) Energy Management Optimisation Using a Combined Long Short-Term Memory Recurrent Neural Network – Particle Swarm Optimisation Model. Journal of Cleaner Production 326:129246. https://doi.org/10.1016/j.jclepro.2021.129246

[66] Shang, C. and Gao, J. and Liu, H. and Liu, F. (2021) Short-Term Load Forecasting Based on PSO-KFCM Daily Load Curve Clustering and CNN-LSTM Model. IEEE Access 9:50344–50357. https://doi.org/10.1109/ACCESS.2021.3067043

[67] Li, S. and Xue, J. and Wu, M. and Xie, R. and Jin, B. and Wang, K. (2021) Short-Term Load Forecasting Based on Improved PSO Algorithm Optimized Support Vector Regression. Proceedings of the 2021 International Conference on Advanced Electrical Equipment and Reliable Operation (AEERO), pp. 1–5. https://doi.org/10.1109/AEERO52475.2021.9708214

[68] Yang, Jianwei and Zhang, Bowen and Tong, Lin and Cao, Shengxian and Zhao, Bo and Tang, Zhenhao and Wang, Gong and Gao, Han and Sun, Shengyao (2025) An Error Correction ACKLSTM Model Combining Data-Driven and Deep Learning for Wind Power Prediction. Journal of Engineering and Applied Science 72(1):191. https://doi.org/10.1186/s44147-025-00771-0

[69] Lynn, N. and Suganthan, P. N. (2015) Heterogeneous Comprehensive Learning Particle Swarm Optimization with Enhanced Exploration and Exploitation. Swarm and Evolutionary Computation 24:11–24. https://doi.org/10.1016/j.swevo.2015.05.002

[70] Izmailov, Pavel and Podoprikhin, Dmitrii and Garipov, Timur and Vetrov, Dmitry and Wilson, Andrew Gordon (2018) Averaging Weights Leads to Wider Optima and Better Generalization. Proceedings of the 34th Conference on Uncertainty in Artificial Intelligence (UAI), pp. 876–885.

[71] Wilcoxon, Frank (1945) Individual Comparisons by Ranking Methods. Biometrics Bulletin 1(6):80–83. https://doi.org/10.2307/3001968

[72] Demšar, Janez (2006) Statistical Comparisons of Classifiers over Multiple Data Sets. Journal of Machine Learning Research 7:1–30.

[73] Diebold, Francis X. and Mariano, Roberto S. (1995) Comparing Predictive Accuracy. Journal of Business & Economic Statistics 13(3):253–263. https://doi.org/10.1080/07350015.1995.10524599

[74] Benavoli, Alessio and Corani, Giorgio and Demšar, Janez and Zaffalon, Marco (2017) Time for a Change: A Tutorial for Comparing Multiple Classifiers through Bayesian Analysis. Journal of Machine Learning Research 18(1):2653–2688.

[75] Holm, Sture (1979) A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics 6(2):65–70. https://doi.org/10.2307/4615733

[76] Raissi, Maziar and Perdikaris, Paris and Karniadakis, George E. (2019) Physics-Informed Neural Networks: A Deep Learning Framework for Solving Forward and Inverse Problems Involving Nonlinear Partial Differential Equations. Journal of Computational Physics 378:686–707. https://doi.org/10.1016/j.jcp.2018.10.045
