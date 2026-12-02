#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_submission_docs.py
Generates COVER_LETTER_NCAA.docx and DECLARATIONS_NCAA.docx conforming strictly
to Springer Nature Neural Computing and Applications (NCAA) editorial policies:
- Concise, prestigious, authoritative academic tone (~1.5 pages)
- Transparent reporting of NLinear benchmark dominance and positioning of
  PSO-TCWavKAN as an exploratory investigation of Continuous Wavelet KANs
- Clear distinction between peak inference VRAM (0.26 / 3.29 MB) and dynamic activation delta (47.1 / 122.4 KB)
- Exact reconciled metrics matching the paper: latency 3.88 +- 0.30 ms, PatchTST 1.99M params vs 800.7K
- Explicit references to Remark 1 (Architectural Reduction) and Remark 2 (Complexity and FLOP Accounting)
- 5 nominated independent international peer reviewers with verifiable institutional email addresses
- 100% unified Springer Nature declarations with explicit open-source MIT License
"""

import os
import shutil
import subprocess
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH


def create_cover_letter(output_path="COVER_LETTER_NCAA.docx"):
    doc = docx.Document()
    doc.core_properties.author = "Phu Toan Nguyen"
    doc.core_properties.title = "Cover Letter - PSO-TCWavKAN (NCAA Submission)"

    for section in doc.sections:
        section.top_margin = Inches(0.70)
        section.bottom_margin = Inches(0.70)
        section.left_margin = Inches(0.80)
        section.right_margin = Inches(0.80)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(9.5)
    style.font.color.rgb = RGBColor(0x22, 0x22, 0x22)

    # Date
    p_date = doc.add_paragraph()
    r_date = p_date.add_run("November 2026")
    r_date.font.size = Pt(9.5)
    p_date.paragraph_format.space_after = Pt(2)

    # Recipient
    p_recipient = doc.add_paragraph()
    r = p_recipient.add_run(
        "Prof. John MacIntyre\n"
        "Editor-in-Chief, Neural Computing and Applications\n"
        "Springer Nature London / University of Sunderland, United Kingdom"
    )
    r.font.size = Pt(9.5)
    r.bold = True
    p_recipient.paragraph_format.space_after = Pt(3)

    # Subject
    p_subj = doc.add_paragraph()
    r_subj = p_subj.add_run(
        "SUBJECT: Submission of Original Research Article: \"PSO-TCWavKAN: Swarm-Optimized "
        "Temporal Continuous Wavelet Kolmogorov–Arnold Networks for Power Transformer Thermal "
        "Dynamics Forecasting\""
    )
    r_subj.bold = True
    r_subj.font.size = Pt(10)
    p_subj.paragraph_format.space_after = Pt(3)

    # Salutation
    p_sal = doc.add_paragraph()
    p_sal.add_run("Dear Prof. John MacIntyre,").font.size = Pt(9.5)
    p_sal.paragraph_format.space_after = Pt(2)

    # Intro
    p_intro = doc.add_paragraph()
    p_intro.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_intro.paragraph_format.space_after = Pt(3)
    p_intro.paragraph_format.line_spacing = 1.05
    p_intro.add_run(
        "I am pleased to submit my original research manuscript entitled \"PSO-TCWavKAN: "
        "Swarm-Optimized Temporal Continuous Wavelet Kolmogorov–Arnold Networks for Power "
        "Transformer Thermal Dynamics Forecasting\" for peer review and publication consideration "
        "as an Original Research Article in Neural Computing and Applications."
    )

    def add_sec_heading(title):
        h = doc.add_heading(level=2)
        h.paragraph_format.space_before = Pt(4)
        h.paragraph_format.space_after = Pt(1)
        h.paragraph_format.keep_with_next = True
        rh = h.add_run(title)
        rh.font.name = "Times New Roman"
        rh.font.size = Pt(10)
        rh.bold = True
        rh.font.color.rgb = RGBColor(0x00, 0x33, 0x66)

    # Section 1
    add_sec_heading("1. Context and Methodological Motivation")
    p1 = doc.add_paragraph()
    p1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p1.paragraph_format.space_after = Pt(1.5)
    p1.paragraph_format.line_spacing = 1.05
    p1.add_run(
        "This manuscript presents an in-depth architectural and empirical investigation into Continuous Wavelet "
        "Kolmogorov–Arnold Networks (KANs) for long-term time series forecasting on industrial power transformer telemetry. "
        "Predicting top-oil temperature (OT) trajectories across multi-day horizons (96 to 720 hours) is critical for "
        "monitoring cellulose insulation degradation and scheduling Dynamic Thermal Rating (DTR) under IEEE Std C57.91-2011 "
        "and IEC 60076-7. Standard discrete B-spline KANs suffer from periodic knot-grid re-allocation (which repeatedly "
        "disrupts Adam/AdamW momentum accumulators) and boundary gradient collapse. To address these limitations, we formulate "
        "a hybrid architecture combining Reversible Instance Normalization (RevIN), multi-kernel trend decomposition, "
        "infinitely differentiable (C\u221e) continuous Morlet wavelet edge activations, and a leak-free Clerc-constrained "
        "Comprehensive Learning Particle Swarm Optimizer (\u03c7 \u2248 0.7298) operating on a training proxy."
    )

    # Section 2
    add_sec_heading("2. Principal Architectural and Empirical Contributions")
    findings = [
        ("Long-Horizon Wavelet Harmonic Tracking: ",
         "On the standard ETTh1 benchmark at extended horizon H=720, continuous wavelet decomposition effectively tracks "
         "harmonic thermal cycles, yielding an MSE of 0.1081 \u00b1 0.0138—improving upon un-optimized TCWavKAN (0.1242, +12.96%), "
         "PatchTST (0.1231, +12.19%), iTransformer (0.1393, +22.40%), and DLinear (0.1758, +38.51%)."),
        ("Benchmark Scope & Linear Baseline Dominance: ",
         "Across the comprehensive 16-configuration benchmark (H \u2208 {96, 192, 336, 720} on ETTh1 and ETTh2 across 5 seeds), "
         "simple shift-normalized linear projections (NLinear) establish the strongest overall performance, achieving the lowest "
         "overall average MSE (0.1764 vs. 0.1837 for PSO-TCWavKAN) and lowest overall average MAE (0.3013 vs. 0.3021), particularly "
         "excelling on volatile regimes (ETTh2). This demonstrates the enduring efficacy of direct linear projections and establishes "
         "that KAN non-linearities must be applied judiciously for specific harmonic regimes."),
        ("Inductive Bias and Component Drivers: ",
         "Systematic component ablations prove that Reversible Instance Normalization (RevIN) is the primary driver of accuracy "
         "under distribution shift (omitting RevIN degrades MSE by +59.40%), while the continuous Morlet wavelet basis eliminates "
         "the 18 knot-grid updates and runtime overhead of discrete B-splines."),
        ("Theoretical Architectural Properties: ",
         "Remark 1 (Architectural Reduction Property) demonstrates analytically that the hybrid framework asymptotically reduces "
         "to a linear trend-seasonal decomposition baseline as the gating weight vanishes (g \u2192 0), initiating in a balanced dual "
         "regime (g^(0) \u2248 0.3775 with b_g = -0.5). Remark 2 (Complexity and FLOP Accounting) establishes that the temporal "
         "backbone scales as O(B \u00b7 L \u00b7 H), with direct linear projections accounting for 60.6% of single-sample forward MACs "
         "(0.968 MFLOPs / 1.597 MFLOPs at L=336, H=720), avoiding quadratic attention overhead."),
        ("Edge Computational Footprint: ",
         "PSO-TCWavKAN maintains a compact budget of 49.8K to 800.7K parameters (800.7K at L=336, H=720 vs. 1.99M parameters "
         "[1,993,682] for PatchTST Lite and 243K for NLinear). On an NVIDIA Tesla T4 GPU (B=1), total peak inference VRAM is "
         "0.26 MB at (96, 96) and 3.29 MB at (336, 720) (comprising weights and persistent buffers, with incremental dynamic "
         "activation deltas of only 47.1 KB and 122.4 KB, compared to 7.52 MB for PatchTST Lite and 16.04–34.76 MB during training). "
         "Synchronized inference latency averages 3.61 \u00b1 0.15 ms at (96, 96) and 3.88 \u00b1 0.30 ms at (336, 720), well within "
         "1-minute to 15-minute utility SCADA polling intervals."),
    ]
    for b_title, b_desc in findings:
        bp = doc.add_paragraph(style="List Bullet")
        bp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        bp.paragraph_format.space_after = Pt(1)
        bp.paragraph_format.line_spacing = 1.05
        bp.add_run(b_title).bold = True
        bp.add_run(b_desc)

    # Section 3
    add_sec_heading("3. Concrete Value to the NCAA Readership")
    p_val = doc.add_paragraph()
    p_val.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_val.paragraph_format.space_after = Pt(1.5)
    p_val.paragraph_format.line_spacing = 1.05
    p_val.add_run(
        "This work provides essential inductive bias insights for the neural computing and power systems communities. "
        "By systematically comparing continuous wavelet edge functions against modern transformers, temporal convolutions, "
        "and direct linear projections across 395 experimental executions and 5 random seeds, the manuscript delineates "
        "precisely when nonlinear multiscale decomposition provides value and when linear projections are optimal. "
        "Complete PyTorch implementations, 144 pre-computed prediction arrays, and dual-GPU replication scripts are openly "
        "hosted under the MIT License on GitHub (https://github.com/nphu211206/KAN-PSO-Transformer-Forecasting) and "
        "permanently archived on Zenodo (https://doi.org/10.5281/zenodo.24200012)."
    )

    # Section 4
    add_sec_heading("4. Recommended Independent International Peer Reviewers")
    p_rev_intro = doc.add_paragraph()
    p_rev_intro.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_rev_intro.paragraph_format.space_after = Pt(1)
    p_rev_intro.paragraph_format.line_spacing = 1.05
    p_rev_intro.add_run(
        "I respectfully nominate the following independent international professors with specialized expertise in "
        "transformer thermal modeling, time series machine learning, and continuous neural representations:"
    )
    reviewers = [
        ("Prof. Stefan Tenbohlen", "Institute of Power Transmission and High Voltage Technology (IEH), University of Stuttgart, Germany",
         "stefan.tenbohlen@ieh.uni-stuttgart.de", "Power transformer thermal dynamics, fiber-optic hot-spot monitoring, dynamic thermal rating, IEEE/IEC standards."),
        ("Prof. Zoran Radaković", "School of Electrical Engineering, University of Belgrade, Serbia",
         "radakovic@etf.bg.ac.rs", "Thermal modeling of oil-immersed transformers, hydrodynamic fluid-thermal coupling, hot-spot calculation under dynamic loads."),
        ("Prof. George J. Anders", "Faculty of Electrical, Electronic, Computer and Control Engineering, Lodz University of Technology, Poland (IEEE Life Fellow)",
         "george.anders@p.lodz.pl", "Power equipment thermal rating, IEEE Std C57.91 and IEC 60076-7 thermal loading standards, probabilistic asset life modeling."),
        ("Prof. Stephan Günnemann", "Department of Computer Science and Munich Data Science Institute (MDSI), Technical University of Munich (TUM), Germany",
         "s.guennemann@tum.de", "Machine learning for dynamical systems, continuous-time temporal representations, reliable deep learning for physical telemetry."),
        ("Prof. Jose C. Principe", "Computational NeuroEngineering Laboratory (CNEL), Department of ECE, University of Florida, USA (IEEE Life Fellow)",
         "principe@cnel.ufl.edu", "Continuous-time neural networks, kernel methods, nonlinear signal processing, multiscale wavelet representations."),
    ]
    for r_name, r_affil, r_email, r_exp in reviewers:
        rp = doc.add_paragraph(style="List Bullet")
        rp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        rp.paragraph_format.space_after = Pt(1)
        rp.paragraph_format.line_spacing = 1.05
        rp.add_run(f"{r_name}").bold = True
        rp.add_run(f" ({r_affil}; Email: {r_email}) — Specialization: {r_exp}")

    # Section 5
    add_sec_heading("5. Declarations and AI Disclosure")
    p_dec = doc.add_paragraph()
    p_dec.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_dec.paragraph_format.space_after = Pt(2)
    p_dec.paragraph_format.line_spacing = 1.05
    p_dec.add_run(
        "The manuscript is original, has not been published previously, and is not under consideration elsewhere. "
        "Submitted under Springer Nature's Traditional Subscription Model (no author-facing charges). The author declares "
        "no competing financial or non-financial interests. In accordance with Springer Nature policy, generative AI was "
        "used solely for copy-editing, grammatical refinement, and document formatting. The author independently conceived "
        "all hypotheses, formulated the architecture, conducted all 395 experimental executions, and takes full responsibility "
        "for all scientific claims, results, and final manuscript content."
    )

    p_close = doc.add_paragraph()
    p_close.paragraph_format.space_before = Pt(3)
    p_close.paragraph_format.space_after = Pt(2)
    p_close.paragraph_format.keep_with_next = True
    p_close.add_run("Thank you very much for your time, consideration, and editorial stewardship of this submission.\n\nSincerely yours,")

    p_sig = doc.add_paragraph()
    p_sig.paragraph_format.line_spacing = 1.05
    p_sig.paragraph_format.keep_together = True
    rn = p_sig.add_run("Phu Toan Nguyen\n")
    rn.bold = True
    rn.font.size = Pt(9.5)
    p_sig.add_run(
        "Faculty of Information Technology, Hanoi University of Business and Technology (HUBT)\n"
        "No. 29A, Lane 124, Vinh Tuy Street, Vinh Hung Ward, Hai Ba Trung District, Hanoi 100000, Vietnam\n"
        "Email: nphu211206@gmail.com | ORCID: 0009-0005-0529-2131 (https://orcid.org/0009-0005-0529-2131)"
    )

    doc.save(output_path)
    print(f"Successfully created {output_path}")


def create_declarations(output_path="DECLARATIONS_NCAA.docx"):
    doc = docx.Document()
    doc.core_properties.author = "Phu Toan Nguyen"
    doc.core_properties.title = "Official Declarations - PSO-TCWavKAN (NCAA Submission)"

    for section in doc.sections:
        section.top_margin = Inches(0.55)
        section.bottom_margin = Inches(0.55)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(9)
    style.font.color.rgb = RGBColor(0x22, 0x22, 0x22)

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_after = Pt(1)
    rt = p_title.add_run("Official Declarations for Manuscript Submission")
    rt.bold = True
    rt.font.size = Pt(12)
    rt.font.color.rgb = RGBColor(0x00, 0x33, 0x66)

    p_meta = doc.add_paragraph()
    p_meta.paragraph_format.space_after = Pt(4)
    p_meta.paragraph_format.line_spacing = 1.03
    rm = p_meta.add_run(
        "Target Journal: Neural Computing and Applications (Springer Nature London, ISSN: 0941-0643 / 1433-3058)\n"
        "Manuscript Title: PSO-TCWavKAN: Swarm-Optimized Temporal Continuous Wavelet Kolmogorov–Arnold Networks "
        "for Power Transformer Thermal Dynamics Forecasting\n"
        "Author: Phu Toan Nguyen (Faculty of Information Technology, Hanoi University of Business and Technology, Hanoi, Vietnam)\n"
        "Email: nphu211206@gmail.com | ORCID: 0009-0005-0529-2131"
    )
    rm.font.size = Pt(8)
    rm.font.italic = True

    declarations_data = [
        ("1. Funding", "The author declares that no funds, grants, or other external financial support were received during the preparation of this manuscript."),
        ("2. Competing Interests", "The author declares no competing financial or non-financial interests related to this manuscript."),
        ("3. Ethics Approval and Consent to Participate", "Not applicable. This study does not involve human participants, human data, human tissue, or vertebrate animals."),
        ("4. Consent for Publication", "Not applicable. This manuscript contains no individual personal data, personal identifiers, or personal images in any form."),
        ("5. Clinical Trial Number", "Not applicable. This study does not report results from a clinical trial."),
        ("6. Availability of Data and Materials",
         "All benchmark telemetry datasets analyzed in this study are publicly accessible in the Electricity Transformer "
         "Temperature (ETT) repository at https://github.com/zhouhaoyi/ETDataset. The processed ETTh1 and ETTh2 partitions "
         "follow the canonical 12/4/4-month LTSF split protocol. Pre-computed prediction arrays (144 NPZ files) and complete "
         "395-run experimental data are available in the project repository."),
        ("7. Code Availability",
         "Complete PyTorch training pipelines, dual-GPU verification scripts, 600 DPI figure generation scripts, experimental data tables, "
         "and 144 NPZ prediction/ground-truth arrays are openly hosted under the open-source MIT License at "
         "https://github.com/nphu211206/KAN-PSO-Transformer-Forecasting and preserved for permanent archival at "
         "Zenodo (https://doi.org/10.5281/zenodo.24200012)."),
        ("8. Author Contributions",
         "Phu Toan Nguyen (ORCID: 0009-0005-0529-2131): Conceptualization, Methodology, Formal Proofs, Software Implementation, "
         "Statistical Analysis, Visualization, Writing – Original Draft, Writing – Review & Editing."),
        ("9. Use of Artificial Intelligence and AI-Assisted Technologies",
         "The author used generative artificial intelligence (AI-assisted technologies) solely for copy-editing, grammatical refinement, "
         "and document formatting assistance during manuscript preparation. The author independently conceived the research hypotheses, "
         "developed the model architectures and source code, designed the experiments, conducted all empirical benchmarks and statistical "
         "analyses, and takes full responsibility for all scientific claims, formal proofs, and final manuscript content."),
    ]

    for title, text in declarations_data:
        h = doc.add_heading(level=2)
        h.paragraph_format.space_before = Pt(3)
        h.paragraph_format.space_after = Pt(0.5)
        h.paragraph_format.keep_with_next = True
        rh = h.add_run(title)
        rh.font.name = "Times New Roman"
        rh.font.size = Pt(9.5)
        rh.bold = True
        rh.font.color.rgb = RGBColor(0x00, 0x33, 0x66)

        p = doc.add_paragraph()
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.04
        p.add_run(text).font.size = Pt(8.5)

    doc.save(output_path)
    print(f"Successfully created {output_path}")


def sync_copies():
    root = os.path.dirname(os.path.abspath(__file__))
    targets = [
        os.path.join(root, "github_release"),
        os.path.join(root, "SUBMISSION_FILES"),
    ]
    for t in targets:
        if os.path.exists(t):
            for fname in ["COVER_LETTER_NCAA.docx", "DECLARATIONS_NCAA.docx"]:
                src = os.path.join(root, fname)
                dst = os.path.join(t, fname)
                shutil.copy2(src, dst)
                print(f"Mirrored {fname} -> {dst}")


if __name__ == "__main__":
    create_cover_letter("COVER_LETTER_NCAA.docx")
    create_declarations("DECLARATIONS_NCAA.docx")
    sync_copies()
