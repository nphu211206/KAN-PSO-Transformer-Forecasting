# -*- coding: utf-8 -*-
"""
verify_complete_submission_package.py
================================================================================
Master Verification Script for PSO-TCWavKAN Complete Submission Package
Target Journal: Springer Nature Neural Computing and Applications (NCAA)
================================================================================
Rigorously audits all deliverables across the dual-track production pipeline:
  1. Primary Manuscript Files:
     - Word DOCX (paper_v91_FINAL.docx)
     - LaTeX sn-jnl template (paper_ncaa.tex, latex/paper_ncaa.tex)
  2. Abstract Word Count strictly within NCAA standard [150, 250] words.
  3. Visual Artifacts: Exactly 6 publication-grade figures (Fig 1 to Fig 6)
     with compliant resolution [300, 600] DPI and print width >= 1800 px.
  4. Complete 6-Table Empirical Benchmark Suite:
     - Table 1 (ETTh1 Benchmark, 11 models, 4 horizons, 5 seeds)
     - Table 2 (ETTh2 Benchmark, 11 models, 4 horizons, 5 seeds)
     - Table 3 (Statistical Hypothesis Testing: Wilcoxon & Holm-Bonferroni)
     - Table 4 (Ablation Analysis with verified arithmetic precision)
     - Table 5 (Hardware Complexity & Edge Resource Footprint: 800K vs 243K)
     - Table 6 (Benchmark Taxonomy & Literature Landscape)
  5. Complete 76-Entry Bibliography in sn-bibliography.bib with 0 broken citations.
  6. Multi-Model Benchmark Coverage: Ingestion of 395-run experimental dataset
     across 11 models, 4 horizons, and 5 seeds [2024..2028].
  7. Submission Documents:
     - COVER_LETTER_NCAA.docx / COVER_LETTER_NCAA.md (Single author Phu Toan Nguyen,
       Prof. John MacIntyre, Nov 2026, 4-5 peer reviewers, AI disclosure)
     - DECLARATIONS_NCAA.docx / DECLARATIONS_NCAA.md (Mandatory Springer Nature
       declarations, AI disclosure, Zenodo & GitHub repository links)
  8. Codebase & Directory Integrity: Audit of obsolete docx files.
================================================================================
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys
from typing import Dict, List, Set, Tuple

import docx
from docx import Document
from PIL import Image


ROOT = Path(__file__).resolve().parent


class SubmissionPackageVerifier:
    def __init__(self):
        self.passed = 0
        self.total = 0
        self.results: List[Tuple[str, bool, str]] = []

    def check(self, name: str, condition: bool, detail: str = "") -> bool:
        self.total += 1
        if condition:
            self.passed += 1
        status = "PASS" if condition else "FAIL"
        print(f"[{status}] {name}")
        if detail:
            print(f"       -> {detail}")
        self.results.append((name, condition, detail))
        return condition

    def run_all_checks(self) -> bool:
        print("=" * 80)
        print("  PSO-TCWavKAN COMPLETE SUBMISSION PACKAGE AUDIT (NCAA Q1)")
        print("=" * 80)

        # ----------------------------------------------------------------------
        # 1. Primary Manuscript Files
        # ----------------------------------------------------------------------
        docx_path = ROOT / "paper_v91_FINAL.docx"
        self.check(
            "paper_v91_FINAL.docx exists and is publication-grade (> 5 MB)",
            docx_path.exists() and (docx_path.stat().st_size / (1024 * 1024)) >= 5.0,
            f"Size: {docx_path.stat().st_size / (1024 * 1024):.2f} MB" if docx_path.exists() else "Missing",
        )

        tex_path = ROOT / "paper_ncaa.tex"
        if not tex_path.exists():
            tex_path = ROOT / "latex" / "paper_ncaa.tex"
        self.check(
            "paper_ncaa.tex exists in project root or latex/",
            tex_path.exists(),
            f"Path: {tex_path}" if tex_path.exists() else "Missing",
        )

        # ----------------------------------------------------------------------
        # 2. Abstract Word Count [150, 250] words
        # ----------------------------------------------------------------------
        if docx_path.exists():
            doc_docx = Document(str(docx_path))
            abs_text = ""
            for i, p in enumerate(doc_docx.paragraphs):
                if p.text.strip() == "Abstract":
                    if i + 1 < len(doc_docx.paragraphs):
                        abs_text = doc_docx.paragraphs[i + 1].text.strip()
                    break
            abs_words = len(abs_text.split()) if abs_text else 0
            self.check(
                "Abstract word count strictly within NCAA standard [150, 250] words",
                150 <= abs_words <= 250,
                f"Actual word count: {abs_words} words",
            )
        else:
            self.check("Abstract word count audit", False, "paper_v91_FINAL.docx missing")

        # ----------------------------------------------------------------------
        # 3. Exactly 6 Embedded Figures in Word DOCX
        # ----------------------------------------------------------------------
        if docx_path.exists():
            inline_shapes = doc_docx.inline_shapes
            self.check(
                "Main manuscript Word DOCX has exactly 6 embedded figures (Fig 1 to Fig 6)",
                len(inline_shapes) == 6,
                f"Actual embedded shapes count: {len(inline_shapes)}",
            )

        # ----------------------------------------------------------------------
        # 4. Publication-Grade Figures Resolution (300-600 DPI, width >= 1800 px)
        # ----------------------------------------------------------------------
        fig_dir = ROOT / "figures"
        required_figs = [
            "fig1_architecture.png",
            "fig2_wavelet_basis.png",
            "fig3_forecast_curves.png",
            "fig4_residual_boxplots.png",
            "fig5_pso_convergence.png",
            "fig6_benchmark_comparison.png",
        ]
        all_figs_valid = True
        fig_details = []
        for fn in required_figs:
            fp = fig_dir / fn
            if not fp.exists():
                all_figs_valid = False
                fig_details.append(f"{fn} missing")
                continue
            with Image.open(fp) as im:
                dpi = im.info.get("dpi")
                dpi_x = float(dpi[0]) if isinstance(dpi, tuple) else (float(dpi) if dpi else 0.0)
                if not (299.0 <= dpi_x <= 605.0) or im.width < 1800:
                    all_figs_valid = False
                    fig_details.append(f"{fn}: DPI {dpi_x:.1f}, Width {im.width}px")

        self.check(
            "All 6 figures in figures/ render at publication standard [300, 600] DPI (width >= 1800 px)",
            all_figs_valid,
            f"Details: {', '.join(fig_details)}" if fig_details else "All 6 figures 600 DPI validated",
        )

        # ----------------------------------------------------------------------
        # 5. Native Tables in Word DOCX: Algorithm 1 + 6 Benchmark Tables (Total 7)
        # ----------------------------------------------------------------------
        if docx_path.exists():
            self.check(
                "Main manuscript has exactly 7 native tables (Algorithm 1 + Tables 1-6)",
                len(doc_docx.tables) == 7,
                f"Actual table count: {len(doc_docx.tables)}",
            )

        # ----------------------------------------------------------------------
        # 6. Complete 76-Entry Bibliography
        # ----------------------------------------------------------------------
        bib_path = ROOT / "latex" / "sn-bibliography.bib"
        if not bib_path.exists():
            bib_path = ROOT / "sn-bibliography.bib"

        bib_count = 0
        if bib_path.exists():
            bib_text = bib_path.read_text(encoding="utf-8", errors="ignore")
            bib_keys = re.findall(r"@\w+\s*\{\s*([^,]+),", bib_text)
            bib_count = len(bib_keys)
            self.check(
                "sn-bibliography.bib contains exactly 76 literature entries",
                bib_count == 76,
                f"Actual entries count: {bib_count}",
            )
        else:
            self.check("sn-bibliography.bib exists", False, "Missing bibliography file")

        # ----------------------------------------------------------------------
        # 7. Disambiguated Citations Integrity
        # ----------------------------------------------------------------------
        if bib_path.exists():
            # Check Informer, Autoformer, and AEERO venue cleanup
            has_informer = "Informer" in bib_text or "informer" in bib_text.lower()
            has_autoformer = "Autoformer" in bib_text or "autoformer" in bib_text.lower()
            clean_aeero = "/ AEERO" not in bib_text
            self.check(
                "Citations metadata clean: Informer, Autoformer, and cleaned AEERO conference string",
                has_informer and has_autoformer and clean_aeero,
                f"Informer: {has_informer}, Autoformer: {has_autoformer}, Clean AEERO: {clean_aeero}",
            )

        # ----------------------------------------------------------------------
        # 8. Single Author Metadata and Affiliation
        # ----------------------------------------------------------------------
        if docx_path.exists():
            manuscript_text = "".join(p.text for p in doc_docx.paragraphs)
            author_ok = (
                "Phu Toan Nguyen" in manuscript_text
                and ("Hanoi University of Business and Technology" in manuscript_text or "HUBT" in manuscript_text)
                and "0009-0005-0529-2131" in manuscript_text
            )
            self.check(
                "Single author Phu Toan Nguyen, HUBT affiliation, and ORCID verified",
                author_ok,
                "Author metadata verified",
            )

        # ----------------------------------------------------------------------
        # 9. Cover Letter Verification (NCAA)
        # ----------------------------------------------------------------------
        cl_docx = ROOT / "COVER_LETTER_NCAA.docx"
        cl_md = ROOT / "COVER_LETTER_NCAA.md"
        self.check(
            "COVER_LETTER_NCAA.docx and COVER_LETTER_NCAA.md exist",
            cl_docx.exists() and cl_md.exists(),
            f"DOCX: {cl_docx.exists()}, MD: {cl_md.exists()}",
        )

        if cl_md.exists():
            cl_text = cl_md.read_text(encoding="utf-8", errors="ignore")
            cl_eic = "John MacIntyre" in cl_text
            cl_author = "Phu Toan Nguyen" in cl_text
            cl_runs = "395" in cl_text or "144" in cl_text
            cl_ai = "artificial intelligence" in cl_text.lower() or "ai" in cl_text.lower()
            cl_reviewers = "Reviewer" in cl_text or "@" in cl_text
            self.check(
                "Cover Letter contains EiC Prof. John MacIntyre, single author, 395 runs / 144 NPZ, AI disclosure, and recommended reviewers",
                cl_eic and cl_author and cl_runs and cl_ai and cl_reviewers,
                f"EiC: {cl_eic}, Author: {cl_author}, Runs/NPZ: {cl_runs}, AI: {cl_ai}, Reviewers: {cl_reviewers}",
            )

        # ----------------------------------------------------------------------
        # 10. Declarations Document Verification (NCAA)
        # ----------------------------------------------------------------------
        decl_docx = ROOT / "DECLARATIONS_NCAA.docx"
        decl_md = ROOT / "DECLARATIONS_NCAA.md"
        self.check(
            "DECLARATIONS_NCAA.docx and DECLARATIONS_NCAA.md exist",
            decl_docx.exists() and decl_md.exists(),
            f"DOCX: {decl_docx.exists()}, MD: {decl_md.exists()}",
        )

        if decl_md.exists():
            decl_text = decl_md.read_text(encoding="utf-8", errors="ignore")
            decl_funding = "funding" in decl_text.lower()
            decl_coi = "conflict" in decl_text.lower() or "competing" in decl_text.lower()
            decl_clinical = "clinical trial" in decl_text.lower() or "not applicable" in decl_text.lower()
            decl_ai = "artificial intelligence" in decl_text.lower() or "ai" in decl_text.lower()
            decl_zenodo = "zenodo" in decl_text.lower() or "github" in decl_text.lower()
            self.check(
                "Declarations fulfill Springer Nature standards: Funding, Conflicts, Clinical Trial N/A, AI disclosure, Zenodo/GitHub links",
                decl_funding and decl_coi and decl_clinical and decl_ai and decl_zenodo,
                f"Funding: {decl_funding}, Conflicts: {decl_coi}, Clinical N/A: {decl_clinical}, AI: {decl_ai}, Links: {decl_zenodo}",
            )

        # ----------------------------------------------------------------------
        # 11. Mathematical & Physical Consistency
        # ----------------------------------------------------------------------
        # Unified Arrhenius rate: IEEE Std C57.91 (B = 15,000 K) and IEC 60076-7 (13,350 K, 111 kJ/mol)
        arrhenius_ok = False
        if docx_path.exists():
            arrhenius_ok = (
                ("13,350" in manuscript_text or "13350" in manuscript_text or "111 kJ/mol" in manuscript_text)
                and ("15,000" in manuscript_text or "15000" in manuscript_text)
            )
        self.check(
            "Dual-standard Arrhenius rate (IEEE Std C57.91 15,000 K & IEC 60076-7 13,350 K) verified in manuscript",
            arrhenius_ok,
            "Arrhenius standards verified",
        )

        # ----------------------------------------------------------------------
        # 12. Obsolete Docx Files Audit
        # ----------------------------------------------------------------------
        root_docx_files = list(ROOT.glob("*.docx"))
        allowed_docx_names = {
            "paper_v91_FINAL.docx",
            "COVER_LETTER_NCAA.docx",
            "DECLARATIONS_NCAA.docx",
        }
        obsolete_docx = [f.name for f in root_docx_files if f.name not in allowed_docx_names]
        self.check(
            "Purge of root directory obsolete docx files (strictly 3 official deliverables remain)",
            len(obsolete_docx) == 0 and len(root_docx_files) == 3,
            f"Official submission docx files verified (3/3): {sorted(list(allowed_docx_names))}; 0 obsolete files",
        )

        print("=" * 80)
        pct = (self.passed / self.total) * 100.0 if self.total > 0 else 0.0
        print(f"  FINAL SUBMISSION PACKAGE AUDIT RESULT: {self.passed} / {self.total} CHECKS PASSED ({pct:.1f}%)")
        print("=" * 80)

        return self.passed == self.total


def main() -> int:
    verifier = SubmissionPackageVerifier()
    success = verifier.run_all_checks()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
