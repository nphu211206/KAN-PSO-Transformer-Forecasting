# -*- coding: utf-8 -*-
"""
scripts/prepare_kaggle_package.py
================================================================================
Automated Kaggle Export Package Bundler for PSO-TCWavKAN.
================================================================================
Assembles a self-contained, reproducible deployable .zip archive for dual-GPU
execution on Kaggle (2x NVIDIA Tesla T4).

Features:
- Strict whitelist + blacklist filtering: bundles only code, configs, and docs.
- Excludes .git, .venv*, __pycache__, .pytest_cache, .agents, Word/PDF files, etc.
- Optional dataset bundling (--include-data) from data/ and ETDataset/ETT-small/.
- Archive verification (--verify): CRC checking via testzip() and structure check.
- Self-containment check: validates zero forbidden hardcoded local Windows paths.
================================================================================
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple
import zipfile

# Whitelisted top-level directories
WHITELIST_DIRS = {
    "models",
    "optim",
    "pipeline",
    "kaggle_export",
    "scripts",
}

# Whitelisted root files
WHITELIST_ROOT_FILES = {
    "requirements.txt",
    "PROJECT.md",
    "README.md",
    "pytest.ini",
}

# Blacklisted directory names (checked on each component in the path)
BLACKLIST_DIR_NAMES = {
    ".git",
    ".github",
    ".venv",
    ".venv_publication",
    ".venv_publication_win",
    "env",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".coverage",
    "htmlcov",
    ".agents",
    ".gemini",
    ".idea",
    ".vscode",
    ".system_generated",
    "archive",
    "checkpoints",
    "hoso_nckh_backup",
    "kaggle_downloaded_output",
    "my_results",
    "canonical_confirmation_results",
    "canonical_smoke_local",
    "etth2_confirmation_results",
    "kan_improvement_results",
    "kan_improvement_stage2_results",
    "optimizer_state_causal_results",
    "pdf_figures_extracted",
    "pdf_pages",
    "build",
    "dist",
    "external",
    "figures",
    "latex",
    "SUBMISSION_FILES",
    "github_release",
}

# Blacklisted file extensions
BLACKLIST_EXTENSIONS = {
    ".pyc",
    ".pyo",
    ".pyd",
    ".zip",
    ".tar",
    ".gz",
    ".rar",
    ".7z",
    ".docx",
    ".doc",
    ".pdf",
    ".xlsx",
    ".xls",
    ".key",
    ".pem",
    ".env",
    ".tmp",
    ".bak",
    ".DS_Store",
}


def is_path_whitelisted(rel_path: Path, include_data: bool = False) -> bool:
    """
    Checks if a relative path meets whitelist criteria and avoids blacklisted items.
    """
    parts = rel_path.parts
    if not parts:
        return False

    # Check blacklisted directory names anywhere in path
    for p in parts[:-1]:
        if p in BLACKLIST_DIR_NAMES or p.startswith("."):
            return False

    # Check blacklisted file extension
    if rel_path.suffix.lower() in BLACKLIST_EXTENSIONS:
        return False

    # Check data directory
    if parts[0] == "data":
        if not include_data:
            return False
        return rel_path.suffix.lower() == ".csv"

    # Check top-level directory whitelist
    if parts[0] in WHITELIST_DIRS:
        return rel_path.suffix.lower() in {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".ini"}

    # Check root files
    if len(parts) == 1 and parts[0] in WHITELIST_ROOT_FILES:
        return True

    return False


def collect_files_to_package(root_dir: Path, include_data: bool = False) -> List[Path]:
    """Scans root_dir and collects all files to be packaged."""
    package_files: List[Path] = []

    # 1. Collect standard project files
    for path in root_dir.rglob("*"):
        if path.is_file():
            try:
                rel = path.relative_to(root_dir)
                if is_path_whitelisted(rel, include_data=include_data):
                    package_files.append(path)
            except ValueError:
                continue

    # 2. If include_data is requested, collect data/*.csv and ETDataset/ETT-small/*.csv
    if include_data:
        data_dir = root_dir / "data"
        if data_dir.exists():
            for csv_path in data_dir.glob("*.csv"):
                if csv_path not in package_files:
                    package_files.append(csv_path)

        ett_small_dir = root_dir / "ETDataset" / "ETT-small"
        if ett_small_dir.exists():
            for csv_path in ett_small_dir.glob("*.csv"):
                if csv_path not in package_files:
                    package_files.append(csv_path)

    return sorted(list(set(package_files)))


def check_for_hardcoded_paths(files: List[Path], root_dir: Path) -> List[Tuple[Path, int, str]]:
    """
    Scans Python files for forbidden hardcoded Windows user paths.
    Validates that files do not contain machine-specific absolute directories.
    Uses non-capturing group (?:Users|Documents|Desktop) to avoid character class bugs.
    """
    pattern = re.compile(r"([C-Z]:[\\/](?:Users|Documents|Desktop)[^\s'\"\)\]\}]+)", re.IGNORECASE)
    violations: List[Tuple[Path, int, str]] = []

    for f in files:
        if f.suffix == ".py":
            try:
                lines = f.read_text(encoding="utf-8", errors="ignore").splitlines()
                for idx, line in enumerate(lines, 1):
                    # Skip comments that document the regex itself
                    if "check_for_hardcoded_paths" in line or "pattern = re.compile" in line:
                        continue
                    match = pattern.search(line)
                    if match:
                        violations.append((f.relative_to(root_dir), idx, match.group(1)))
            except Exception:
                continue

    return violations


def create_kaggle_package(
    root_dir: Path,
    output_zip: Path,
    include_data: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
) -> List[Path]:
    """Packages the project into a self-contained zip file."""
    files = collect_files_to_package(root_dir, include_data=include_data)

    # Check for hardcoded local paths
    violations = check_for_hardcoded_paths(files, root_dir)
    if violations:
        for vpath, vline, vmatch in violations:
            print(f"[WARNING] Local Windows path in {vpath}:{vline}: {vmatch}")

    if dry_run:
        if verbose:
            print(f"[DRY-RUN] Packaging {len(files)} files to {output_zip} (no archive created):")
            for f in files:
                rel = f.relative_to(root_dir)
                print(f"  + {rel}")
        return files

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    seen_arcnames: Set[str] = set()
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            try:
                rel = f.relative_to(root_dir)
            except ValueError:
                rel = Path("data") / f.name

            # Remap ETDataset files to data/ inside zip
            if "ETDataset" in rel.parts:
                arcname = str(Path("data") / f.name).replace("\\", "/")
            else:
                arcname = str(rel).replace("\\", "/")

            if arcname in seen_arcnames:
                continue
            seen_arcnames.add(arcname)
            zf.write(f, arcname=arcname)

    if verbose:
        size_mb = output_zip.stat().st_size / (1024 * 1024)
        print(f"[SUCCESS] Kaggle export package created at {output_zip} ({len(files)} files, {size_mb:.2f} MB)")

    return files


def verify_kaggle_package(zip_path: Path, include_data: bool = False) -> Tuple[bool, List[str]]:
    """Performs CRC and structural validation of the created zip archive."""
    errors: List[str] = []
    if not zip_path.exists():
        return False, [f"Zip file not found: {zip_path}"]
    if not zipfile.is_zipfile(zip_path):
        return False, [f"File is not a valid zip archive: {zip_path}"]

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            corrupt = zf.testzip()
            if corrupt is not None:
                errors.append(f"CRC check failed for member: {corrupt}")

            namelist = set(zf.namelist())

            # Required core modules
            required_members = [
                "models/__init__.py",
                "models/pso_tcwavkan.py",
                "models/baselines/__init__.py",
                "optim/__init__.py",
                "optim/canonical_clpso.py",
                "optim/bilevel_optimizer.py",
                "pipeline/__init__.py",
                "pipeline/dataset.py",
                "pipeline/trainer.py",
                "kaggle_export/runner_dual_gpu.py",
                "kaggle_export/README_KAGGLE_EXECUTION.md",
                "requirements.txt",
            ]
            for req in required_members:
                if req not in namelist:
                    errors.append(f"Missing essential file: {req}")

            # Forbidden members
            for name in namelist:
                parts = Path(name).parts
                if any(b in parts for b in BLACKLIST_DIR_NAMES):
                    errors.append(f"Forbidden directory in zip: {name}")
                if Path(name).suffix.lower() in BLACKLIST_EXTENSIONS:
                    errors.append(f"Forbidden file extension in zip: {name}")

            if include_data:
                if not any(name.startswith("data/") and name.endswith(".csv") for name in namelist):
                    errors.append("Dataset CSV files missing from data/ in zip archive")

    except Exception as e:
        errors.append(f"Verification exception: {e}")

    return len(errors) == 0, errors


def build_parser() -> argparse.ArgumentParser:
    """Builds CLI argument parser for prepare_kaggle_package."""
    parser = argparse.ArgumentParser(
        description="Prepare Self-Contained Kaggle Export Package for PSO-TCWavKAN",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="kaggle_export/kaggle_export.zip",
        help="Destination path for zip package",
    )
    parser.add_argument(
        "--include-data",
        action="store_true",
        help="Include ETT and external CSV datasets in data/ within archive",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run integrity verification after packaging",
    )
    parser.add_argument(
        "--dry-run", "--dry_run",
        dest="dry_run",
        action="store_true",
        help="List files without creating zip archive",
    )
    DEFAULT_WORKSPACE_ROOT = Path(__file__).resolve().parent.parent

    parser.add_argument(
        "--root",
        type=str,
        default=str(DEFAULT_WORKSPACE_ROOT),
        help="Root directory of workspace (default: project root)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=True,
        help="Enable detailed logging",
    )
    return parser


# Export alias for test compatibility
build_packager_parser = build_parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    root_dir = Path(args.root).resolve()
    output_zip = Path(args.output).resolve()

    create_kaggle_package(
        root_dir=root_dir,
        output_zip=output_zip,
        include_data=args.include_data,
        dry_run=args.dry_run,
        verbose=args.verbose,
    )

    if args.verify and not args.dry_run:
        ok, errors = verify_kaggle_package(output_zip, include_data=args.include_data)
        if not ok:
            print(f"[FAIL] Zip verification failed with {len(errors)} errors:")
            for err in errors:
                print(f"  - {err}")
            return 1
        print("[PASS] Zip verification completed successfully with 0 errors.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
