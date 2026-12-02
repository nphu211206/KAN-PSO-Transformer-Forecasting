# Cover Letter for Manuscript Submission to *Neural Computing and Applications* (Springer Nature)

**Date:** November 2026

**To:**  
Prof. John MacIntyre  
Editor-in-Chief, *Neural Computing and Applications*  
Springer Nature London / University of Sunderland, United Kingdom  

**Subject:** Submission of Original Research Article:  
*"PSO-TCWavKAN: Swarm-Optimized Temporal Continuous Wavelet Kolmogorov–Arnold Networks for Power Transformer Thermal Dynamics Forecasting"*  

**Dear Prof. John MacIntyre,**

I am pleased to submit my original research manuscript entitled **"PSO-TCWavKAN: Swarm-Optimized Temporal Continuous Wavelet Kolmogorov–Arnold Networks for Power Transformer Thermal Dynamics Forecasting"** for peer review and publication consideration as an **Original Research Article** in *Neural Computing and Applications*.

---

### 1. Context and Methodological Motivation

This manuscript presents an in-depth architectural and empirical investigation into Continuous Wavelet Kolmogorov–Arnold Networks (KANs) for long-term time series forecasting on industrial power transformer telemetry. Predicting top-oil temperature (OT) trajectories across multi-day horizons (96 to 720 hours) is critical for monitoring cellulose insulation degradation and scheduling Dynamic Thermal Rating (DTR) under IEEE Std C57.91-2011 and IEC 60076-7. Standard discrete B-spline KANs suffer from periodic knot-grid re-allocation (which repeatedly disrupts Adam/AdamW momentum accumulators) and boundary gradient collapse. To address these limitations, we formulate a hybrid architecture combining Reversible Instance Normalization (RevIN), multi-kernel trend decomposition, infinitely differentiable ($C^\infty$) continuous Morlet wavelet edge activations, and a leak-free Clerc-constrained Comprehensive Learning Particle Swarm Optimizer ($\chi \approx 0.7298$) operating on a training proxy.

---

### 2. Principal Architectural and Empirical Contributions

The investigation establishes the following foundational empirical and theoretical findings:

- **Long-Horizon Wavelet Harmonic Tracking**: On the standard ETTh1 benchmark at extended horizon $H=720$, continuous wavelet decomposition effectively tracks harmonic thermal cycles, yielding an MSE of 0.1081 $\pm$ 0.0138—improving upon un-optimized TCWavKAN (0.1242, +12.96%), PatchTST (0.1231, +12.19%), iTransformer (0.1393, +22.40%), and DLinear (0.1758, +38.51%).
- **Benchmark Scope & Linear Baseline Dominance**: Across the comprehensive 16-configuration benchmark ($H \in \{96, 192, 336, 720\}$ on ETTh1 and ETTh2 across 5 seeds), simple shift-normalized linear projections (NLinear) establish the strongest overall performance, achieving the lowest overall average MSE (0.1764 vs. 0.1837 for PSO-TCWavKAN) and lowest overall average MAE (0.3013 vs. 0.3021), particularly excelling on volatile regimes (ETTh2). This demonstrates the enduring efficacy of direct linear projections and establishes that KAN non-linearities must be applied judiciously for specific harmonic regimes.
- **Inductive Bias and Component Drivers**: Systematic component ablations prove that Reversible Instance Normalization (RevIN) is the primary driver of accuracy under distribution shift (omitting RevIN degrades MSE by +59.40%), while the continuous Morlet wavelet basis eliminates the 18 knot-grid updates and runtime overhead of discrete B-splines.
- **Theoretical Architectural Properties**: Remark 1 (Architectural Reduction Property) demonstrates analytically that the hybrid framework asymptotically reduces to a linear trend-seasonal decomposition baseline as the gating weight vanishes ($g \to 0$), initiating in a balanced dual regime ($g^{(0)} \approx 0.3775$ with $b_g = -0.5$). Remark 2 (Complexity and FLOP Accounting) establishes that the temporal backbone scales as $\mathcal{O}(B \cdot L \cdot H)$, with direct linear projections accounting for 60.6% of single-sample forward MACs (0.968 MFLOPs / 1.597 MFLOPs at $L=336, H=720$), avoiding quadratic attention overhead.
- **Edge Computational Footprint**: PSO-TCWavKAN maintains a compact budget of 49.8K to 800.7K parameters (800.7K at $L=336, H=720$ vs. 1.99M parameters [1,993,682] for PatchTST Lite and 243K for NLinear). On an NVIDIA Tesla T4 GPU ($B=1$), total peak inference VRAM is 0.26 MB at $(96, 96)$ and 3.29 MB at $(336, 720)$ (comprising weights and persistent buffers, with incremental dynamic activation deltas of only 47.1 KB and 122.4 KB, compared to 7.52 MB for PatchTST Lite and 16.04–34.76 MB during training). Synchronized inference latency averages 3.61 $\pm$ 0.15 ms at $(96, 96)$ and 3.88 $\pm$ 0.30 ms at $(336, 720)$, well within 1-minute to 15-minute utility SCADA polling intervals.

---

### 3. Concrete Value to the NCAA Readership

This work provides essential inductive bias insights for the neural computing and power systems communities. By systematically comparing continuous wavelet edge functions against modern transformers, temporal convolutions, and direct linear projections across 395 experimental executions and 5 random seeds, the manuscript delineates precisely when nonlinear multiscale decomposition provides value and when linear projections are optimal. Complete PyTorch implementations, 144 pre-computed prediction arrays, and dual-GPU replication scripts are openly hosted under the MIT License on GitHub (`https://github.com/nphu211206/KAN-PSO-Transformer-Forecasting`) and permanently archived on Zenodo (`https://doi.org/10.5281/zenodo.24200012`).

---

### 4. Recommended Independent International Peer Reviewers

I respectfully nominate the following independent international professors with specialized expertise in transformer thermal modeling, time series machine learning, and continuous neural representations:

1. **Prof. Stefan Tenbohlen**  
   Institute of Power Transmission and High Voltage Technology (IEH), University of Stuttgart, Stuttgart, Germany  
   Email: `stefan.tenbohlen@ieh.uni-stuttgart.de`  
   *Specialization:* Power transformer thermal dynamics, fiber-optic hot-spot monitoring, dynamic thermal rating, IEEE/IEC standards.

2. **Prof. Zoran Radaković**  
   School of Electrical Engineering, University of Belgrade, Belgrade, Serbia  
   Email: `radakovic@etf.bg.ac.rs`  
   *Specialization:* Thermal modeling of oil-immersed transformers, hydrodynamic fluid-thermal coupling, hot-spot calculation under dynamic loads.

3. **Prof. George J. Anders**  
   Faculty of Electrical, Electronic, Computer and Control Engineering, Lodz University of Technology, Lodz, Poland (IEEE Life Fellow)  
   Email: `george.anders@p.lodz.pl`  
   *Specialization:* Power equipment thermal rating, IEEE Std C57.91 and IEC 60076-7 thermal loading standards, probabilistic asset life modeling.

4. **Prof. Stephan Günnemann**  
   Department of Computer Science and Munich Data Science Institute (MDSI), Technical University of Munich (TUM), Munich, Germany  
   Email: `s.guennemann@tum.de`  
   *Specialization:* Machine learning for dynamical systems, continuous-time temporal representations, reliable deep learning for physical telemetry.

5. **Prof. Jose C. Principe**  
   Computational NeuroEngineering Laboratory (CNEL), Department of Electrical and Computer Engineering, University of Florida, Gainesville, FL, USA (IEEE Life Fellow)  
   Email: `principe@cnel.ufl.edu`  
   *Specialization:* Continuous-time neural networks, kernel methods, nonlinear signal processing, multiscale wavelet representations.

---

### 5. Declarations and AI Disclosure

The manuscript is original, has not been published previously, and is not under consideration elsewhere. Submitted under Springer Nature's Traditional Subscription Model (no author-facing charges). The author declares no competing financial or non-financial interests. In accordance with Springer Nature policy, generative AI was used solely for copy-editing, grammatical refinement, and document formatting. The author independently conceived all hypotheses, formulated the architecture, conducted all 395 experimental executions, and takes full responsibility for all scientific claims, results, and final manuscript content.

Thank you very much for your time, consideration, and editorial stewardship of this submission.

Sincerely yours,

**Phu Toan Nguyen**  
Faculty of Information Technology, Hanoi University of Business and Technology (HUBT)  
No. 29A, Lane 124, Vinh Tuy Street, Vinh Hung Ward, Hai Ba Trung District, Hanoi 100000, Vietnam  
Email: `nphu211206@gmail.com`  
ORCID iD: [0009-0005-0529-2131](https://orcid.org/0009-0005-0529-2131)
