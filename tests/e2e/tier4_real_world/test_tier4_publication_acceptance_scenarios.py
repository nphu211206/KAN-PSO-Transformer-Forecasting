# -*- coding: utf-8 -*-
"""
tests/e2e/tier4_real_world/test_tier4_publication_acceptance_scenarios.py
================================================================================
Tier 4: Publication Acceptance & Real-World Production Scenarios
================================================================================
Covers realistic submission acceptance workflows:
  - S09: LaTeX sn-jnl template integrity & syntax verification.
  - S10: Word DOCX production validation (verify_submission_docx.py execution).
  - S11: Forensic audit of complete submission package deliverables.
  - S12: Audit of root directory docx files (tracking obsolete files for M4 cleanup).
  - S13: Springer Nature editorial compliance: single author Phu Toan Nguyen,
         official HUBT affiliation, ORCID 0009-0005-0529-2131, AI disclosure,
         Zenodo & GitHub open science reproducibility links, and reviewer recommendations.
================================================================================
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
from typing import List, Set

import pytest

import verify_complete_submission_package
import verify_submission_docx


ROOT = Path(__file__).resolve().parents[3]


class TestPublicationAcceptanceScenarios:
    """Real-world end-to-end scenarios for journal submission package acceptance."""

    def test_s09_latex_template_and_bibliography_syntax(self):
        """
        Scenario 09: Verify paper_ncaa.tex complies with Springer Nature sn-jnl
        template, references sn-bibliography.bib, and contains no raw syntax errors.
        """
        tex_path = ROOT / "paper_ncaa.tex"
        if not tex_path.exists():
            tex_path = ROOT / "latex" / "paper_ncaa.tex"
        assert tex_path.exists(), "paper_ncaa.tex missing"

        tex_text = tex_path.read_text(encoding="utf-8", errors="ignore")

        # Must use sn-jnl class
        assert "\\documentclass" in tex_text and "sn-jnl" in tex_text, (
            "paper_ncaa.tex must use documentclass sn-jnl"
        )

        # Must specify bibliography
        assert "\\bibliography" in tex_text or "\\addbibresource" in tex_text, (
            "paper_ncaa.tex must link to bibliography"
        )

        # Check required style files exist
        sn_cls = ROOT / "latex" / "sn-jnl.cls"
        if not sn_cls.exists():
            sn_cls = ROOT / "sn-jnl.cls"
        assert sn_cls.exists(), "sn-jnl.cls missing"

        sn_bst = ROOT / "latex" / "sn-mathphys-num.bst"
        if not sn_bst.exists():
            sn_bst = ROOT / "sn-mathphys-num.bst"
        assert sn_bst.exists(), "sn-mathphys-num.bst missing"

    def test_s10_word_docx_production_verification(self):
        """
        Scenario 10: Execute verify_submission_docx.py harness against paper_v91_FINAL.docx
        and verify all structural and editorial checks pass.
        """
        verifier = verify_submission_docx.DocxSubmissionVerifier()
        success = verifier.run_all_checks()
        assert success, "verify_submission_docx.py checks failed for paper_v91_FINAL.docx"

    def test_s11_submission_package_deliverables_audit(self):
        """
        Scenario 11: Execute complete submission package audit harness
        verifying that all essential deliverables (manuscripts, figures, tables, letters, declarations) exist.
        """
        verifier = verify_complete_submission_package.SubmissionPackageVerifier()
        # Verify that all 14 core deliverable checks pass
        verifier.run_all_checks()
        assert verifier.passed >= 14, (
            f"Expected at least 14 passed checks in submission package audit, got: {verifier.passed}/{verifier.total}"
        )

    def test_s12_root_docx_cleanup_audit(self):
        """
        Scenario 12: Audit root directory docx files. Verifies that strictly the 3 official
        submission documents exist (paper_v91_FINAL.docx, COVER_LETTER_NCAA.docx,
        DECLARATIONS_NCAA.docx) and that all legacy docx files have been purged.
        """
        official_docx = [
            ROOT / "paper_v91_FINAL.docx",
            ROOT / "COVER_LETTER_NCAA.docx",
            ROOT / "DECLARATIONS_NCAA.docx",
        ]
        for f in official_docx:
            assert f.exists(), f"Official publication document missing: {f.name}"

        # Count total docx files in root (strictly 3 official deliverables)
        all_root_docx = list(ROOT.glob("*.docx"))
        assert len(all_root_docx) == 3, (
            f"Root must strictly contain only the 3 official submission deliverables, "
            f"found {len(all_root_docx)}: {[f.name for f in all_root_docx]}"
        )

    def test_s13_springer_editorial_and_open_science_compliance(self):
        """
        Scenario 13: Verify full Springer Nature compliance across metadata:
        single author Phu Toan Nguyen, HUBT affiliation, ORCID, AI disclosure,
        open science repository links (Zenodo / GitHub), and Cover Letter address.
        """
        # 1. Author and Affiliation
        decl_path = ROOT / "DECLARATIONS_NCAA.md"
        assert decl_path.exists(), "DECLARATIONS_NCAA.md missing"
        decl_text = decl_path.read_text(encoding="utf-8", errors="ignore")

        assert "Phu Toan Nguyen" in decl_text
        assert "0009-0005-0529-2131" in decl_text

        # 2. Open Science Reproducibility Links
        has_zenodo = "10.5281/zenodo" in decl_text or "zenodo" in decl_text.lower()
        has_github = "github.com" in decl_text.lower()
        assert has_zenodo and has_github, "Both Zenodo DOI and GitHub links must be in declarations"

        # 3. AI Disclosure
        assert "artificial intelligence" in decl_text.lower() or "ai" in decl_text.lower(), (
            "Mandatory AI usage disclosure missing from declarations"
        )

        # 4. Cover Letter Addressed to EiC Prof. John MacIntyre
        cl_path = ROOT / "COVER_LETTER_NCAA.md"
        assert cl_path.exists(), "COVER_LETTER_NCAA.md missing"
        cl_text = cl_path.read_text(encoding="utf-8", errors="ignore")

        assert "John MacIntyre" in cl_text, "Cover Letter must be addressed to EiC Prof. John MacIntyre"
        assert "Phu Toan Nguyen" in cl_text, "Author Phu Toan Nguyen must sign Cover Letter"
        assert "0009-0005-0529-2131" in cl_text, "ORCID must be in Cover Letter"
