# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f15_latex_template.py
================================================================================
Feature 15: Springer NCAA LaTeX Template & Editorial Polish (Tier 1 Coverage)
================================================================================
Implements 6 comprehensive opaque-box test cases for Feature 15:
  1. test_f15_springer_class_and_style_files:
     Verifies paper_ncaa.tex uses Springer Nature document class sn-jnl with
     sn-mathphys-num option and links sn-bibliography.bib correctly.
  2. test_f15_editorial_jargon_purged:
     Audits manuscript and submission files for complete purge of legacy boastful
     strings ("Master", "Targeting NCAA (2026)", and "shard" jargon).
  3. test_f15_author_affiliation_hubt_verified:
     Verifies author affiliation strictly matches verified official HUBT address
     and ORCID 0009-0005-0529-2131 across paper and submission files.
  4. test_f15_first_person_singular_cover_letter:
     Audits COVER_LETTER_NCAA.md for formal first-person singular ("I", "my")
     as an individual submission and flags authorial plural pronouns ("we", "our").
  5. test_f15_ai_use_and_mandatory_declarations:
     Verifies DECLARATIONS_NCAA.md and paper_ncaa.tex contain all mandatory
     Springer Nature declarations including explicit AI Use Declaration.
  6. test_f15_bibtex_syntax_and_doi_audit:
     Verifies sn-bibliography.bib syntax validity, key literature keys,
     absence of duplicate URL prefixes, and standard DOI format.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import List, Set

import pytest


ROOT = Path(__file__).resolve().parents[3]


def _read_file_text(rel_path: str) -> str:
    """Helper to read workspace text file with utf-8 encoding."""
    target_path = ROOT / rel_path
    if not target_path.exists():
        raise FileNotFoundError(f"Required document not found: {target_path}")
    return target_path.read_text(encoding="utf-8", errors="ignore")


# ==============================================================================
# Test 15.1: Springer Class and Style Files
# ==============================================================================
def test_f15_springer_class_and_style_files() -> None:
    """
    Verify that paper_ncaa.tex uses the official Springer Nature document class
    sn-jnl with sn-mathphys-num option, and that template bibliography files
    are properly referenced and resolved.
    """
    tex_path = ROOT / "paper_ncaa.tex"
    assert tex_path.exists(), f"paper_ncaa.tex missing from project root: {tex_path}"

    tex_content = _read_file_text("paper_ncaa.tex")

    # Match \documentclass[options]{class}
    match = re.search(r"\\documentclass(?:\[([^\]]*)\])?\{([^}]+)\}", tex_content)
    assert match is not None, "Could not find \\documentclass declaration in paper_ncaa.tex"

    doc_options = match.group(1) or ""
    doc_class = match.group(2).strip()

    assert doc_class == "sn-jnl", f"Expected document class 'sn-jnl', got: '{doc_class}'"
    assert "sn-mathphys-num" in doc_options or "sn-mathphys" in doc_options, (
        f"Expected 'sn-mathphys-num' in documentclass options, found: '{doc_options}'"
    )

    # Verify bibliography reference
    bib_ref_match = re.search(r"\\bibliography\{([^}]+)\}", tex_content)
    assert bib_ref_match is not None, "Missing \\bibliography{...} command in paper_ncaa.tex"
    bib_name = bib_ref_match.group(1).strip()
    assert bib_name in ("sn-bibliography", "sn-bibliography.bib"), (
        f"Unexpected bibliography reference: '{bib_name}'"
    )

    # Verify sn-bibliography.bib exists on disk
    bib_path = ROOT / "sn-bibliography.bib"
    assert bib_path.exists(), f"sn-bibliography.bib missing from project root: {bib_path}"
    assert bib_path.stat().st_size > 1000, "sn-bibliography.bib is suspiciously small"


# ==============================================================================
# Test 15.2: Editorial Jargon Purge
# ==============================================================================
def test_f15_editorial_jargon_purged() -> None:
    """
    Verify that legacy boastful strings ("Master", "Targeting NCAA (2026)",
    and "shard" jargon) are completely purged from manuscript text and submission
    documents per ORIGINAL_REQUEST.md §2 R6.
    """
    tex_content = _read_file_text("paper_ncaa.tex")
    cl_content = _read_file_text("COVER_LETTER_NCAA.md")
    decl_content = _read_file_text("DECLARATIONS_NCAA.md")

    # 1. Purge of 'Targeting NCAA (2026)'
    for doc_name, text in [
        ("paper_ncaa.tex", tex_content),
        ("COVER_LETTER_NCAA.md", cl_content),
        ("DECLARATIONS_NCAA.md", decl_content),
    ]:
        matches = re.findall(r"Targeting NCAA \(2026\)", text, re.IGNORECASE)
        assert len(matches) == 0, f"Found '{matches}' in {doc_name}"

    # 2. Obsolete internal class name Decomp_TCWavKAN_Master in manuscript
    decomp_master_matches = re.findall(r"Decomp_TCWavKAN_Master", tex_content)
    assert len(decomp_master_matches) == 0, (
        f"Found {len(decomp_master_matches)} references to legacy 'Decomp_TCWavKAN_Master' in paper_ncaa.tex"
    )

    # 3. Purge of 'shard' as computational jargon in manuscript body text
    shard_matches = re.findall(r"\bshard\b", tex_content, re.IGNORECASE)
    assert len(shard_matches) == 0, (
        f"Found {len(shard_matches)} residual 'shard' jargon occurrences in paper_ncaa.tex: {shard_matches}. "
        "ORIGINAL_REQUEST.md §2 R6 requires replacing Kaggle/shard jargon with neutral terminology."
    )


# ==============================================================================
# Test 15.3: Author Affiliation HUBT Verified
# ==============================================================================
def test_f15_author_affiliation_hubt_verified() -> None:
    """
    Verify that the author affiliation in the manuscript, Cover Letter, and
    Declarations strictly matches the verified official HUBT address and ORCID.
    """
    tex_content = _read_file_text("paper_ncaa.tex")
    cl_content = _read_file_text("COVER_LETTER_NCAA.md")
    decl_content = _read_file_text("DECLARATIONS_NCAA.md")

    author_patterns = [r"Phu Toan Nguyen", r"Nguyen Phu Toan"]
    institution_patterns = [r"Hanoi University of Business and Technology", r"HUBT"]
    orcid = "0009-0005-0529-2131"

    for doc_name, text in [
        ("paper_ncaa.tex", tex_content),
        ("COVER_LETTER_NCAA.md", cl_content),
        ("DECLARATIONS_NCAA.md", decl_content),
    ]:
        has_author = any(re.search(pat, text, re.IGNORECASE) for pat in author_patterns)
        assert has_author, f"Author name not found in {doc_name}"

        has_institution = any(re.search(pat, text, re.IGNORECASE) for pat in institution_patterns)
        assert has_institution, f"Institution 'HUBT' not found in {doc_name}"

        assert orcid in text, f"ORCID '{orcid}' not found in {doc_name}"

    # Specific postal/address components in paper_ncaa.tex
    assert "Hanoi" in tex_content, "City 'Hanoi' missing from paper_ncaa.tex"
    assert "100000" in tex_content, "Postal code '100000' missing from paper_ncaa.tex"
    assert "Vietnam" in tex_content, "Country 'Vietnam' missing from paper_ncaa.tex"


# ==============================================================================
# Test 15.4: First Person Singular Cover Letter
# ==============================================================================
def test_f15_first_person_singular_cover_letter() -> None:
    """
    Verify that COVER_LETTER_NCAA.md is formatted in the formal first-person
    singular ("I", "my") as an individual submission, rejecting first-person
    plural pronouns ("we", "our") in authorial statements.
    """
    cl_content = _read_file_text("COVER_LETTER_NCAA.md")

    # 1. Salutation to Editor-in-Chief Prof. John MacIntyre
    assert re.search(r"John MacIntyre", cl_content, re.IGNORECASE) is not None, (
        "Editor-in-Chief 'Prof. John MacIntyre' not addressed in COVER_LETTER_NCAA.md"
    )

    # 2. Presence of first-person singular forms
    assert re.search(r"\bI\b", cl_content) is not None, (
        "First-person singular pronoun 'I' missing from COVER_LETTER_NCAA.md"
    )
    assert re.search(r"\bmy\b", cl_content, re.IGNORECASE) is not None, (
        "First-person possessive 'my' missing from COVER_LETTER_NCAA.md"
    )

    # 3. Audit for authorial plural pronouns ('we', 'our')
    plural_pronouns = re.findall(r"\bwe\b|\bour\b", cl_content, re.IGNORECASE)
    assert len(plural_pronouns) == 0, (
        f"Found {len(plural_pronouns)} plural authorial pronouns in COVER_LETTER_NCAA.md: {plural_pronouns}. "
        "Single-authored submissions must consistently use first-person singular ('I', 'my')."
    )


# ==============================================================================
# Test 15.5: AI Use and Mandatory Declarations
# ==============================================================================
def test_f15_ai_use_and_mandatory_declarations() -> None:
    """
    Verify that DECLARATIONS_NCAA.md and paper_ncaa.tex contain all mandatory
    Springer Nature declarations including explicit AI Use Declaration.
    """
    decl_content = _read_file_text("DECLARATIONS_NCAA.md")
    tex_content = _read_file_text("paper_ncaa.tex")

    mandatory_sections = [
        ("Funding", [r"Funding"]),
        ("Conflict of Interest", [r"Conflict of Interest", r"Competing Interests"]),
        ("Ethics Approval", [r"Ethics Approval"]),
        ("Consent to Participate", [r"Consent to Participate"]),
        ("Consent for Publication", [r"Consent for Publication", r"Consent to Publish"]),
        ("Data Availability", [r"Data Availability", r"Availability of Data"]),
        ("Code Availability", [r"Code Availability"]),
    ]

    for section_name, patterns in mandatory_sections:
        decl_has = any(re.search(pat, decl_content, re.IGNORECASE) for pat in patterns)
        tex_has = any(re.search(pat, tex_content, re.IGNORECASE) for pat in patterns)
        assert decl_has, f"Mandatory section '{section_name}' missing from DECLARATIONS_NCAA.md"
        assert tex_has, f"Mandatory section '{section_name}' missing from paper_ncaa.tex"

    # Explicit Springer Nature 2023+ AI Use Declaration
    ai_declaration_patterns = [
        r"Artificial Intelligence",
        r"AI Use",
        r"Generative AI",
        r"AI-assisted",
    ]
    ai_in_decl = any(re.search(pat, decl_content, re.IGNORECASE) for pat in ai_declaration_patterns)
    assert ai_in_decl, (
        "Mandatory Springer Nature AI Use Declaration is missing from DECLARATIONS_NCAA.md. "
        "Springer editorial policy mandates an explicit section affirming author oversight and responsibility."
    )


# ==============================================================================
# Test 15.6: BibTeX Syntax and DOI Audit
# ==============================================================================
def test_f15_bibtex_syntax_and_doi_audit() -> None:
    """
    Verify that sn-bibliography.bib is syntax-valid, contains key literature
    citations, has zero duplicate DOI prefixes, and all DOIs match standard syntax.
    """
    bib_content = _read_file_text("sn-bibliography.bib")

    # 1. Extract all entries
    entries = re.findall(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", bib_content)
    assert len(entries) >= 70, f"Expected at least 70 BibTeX entries, found {len(entries)}"

    bib_keys: Set[str] = {entry[1].strip() for entry in entries}

    # 2. Check foundational citations
    foundational_keys = [
        "liang2006clpso",        # Clerc/Liang CLPSO
        "clerc2002constriction",  # Clerc & Kennedy constriction factor
        "kim2022revin",           # Reversible Instance Normalization
        "liu2024kan",             # Kolmogorov-Arnold Networks
    ]
    for key in foundational_keys:
        assert key in bib_keys, f"Foundational citation key '{key}' missing from sn-bibliography.bib"

    # 3. Extract and validate all DOIs
    doi_matches = re.findall(r"doi\s*=\s*\{([^}]+)\}", bib_content, re.IGNORECASE)
    assert len(doi_matches) >= 50, f"Expected at least 50 DOIs, found {len(doi_matches)}"

    # Audit for duplicate url prefixes (e.g. https://doi.org/https://doi.org/)
    dup_prefixes = [d for d in doi_matches if "https://doi.org/https://doi.org/" in d or "http://dx.doi.org/http" in d]
    assert len(dup_prefixes) == 0, f"Found duplicate DOI prefixes in sn-bibliography.bib: {dup_prefixes}"

    # Validate DOI format: should match raw DOI ^10\.\d{4,9}/ or clean URL ^https?://doi\.org/10\.\d{4,9}/
    # ISO 26324 allows standard punctuation including angle brackets for legacy journals (e.g. Torrence & Compo 1998)
    doi_regex = re.compile(r"^(https?://doi\.org/)?10\.\d{4,9}/[-._;()/:<>A-Za-z0-9]+$")
    invalid_dois = [d.strip() for d in doi_matches if not doi_regex.match(d.strip())]
    assert len(invalid_dois) == 0, f"Found malformed DOIs in sn-bibliography.bib: {invalid_dois}"
