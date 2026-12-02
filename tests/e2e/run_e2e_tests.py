# -*- coding: utf-8 -*-
"""
==============================================================================
tests/e2e/run_e2e_tests.py — Master E2E Test Suite Runner for PSO-TCWavKAN
==============================================================================
Requirement-driven, opaque-box test runner for Springer Nature NCAA Q1 verification.
Executes and coordinates tests across all 4 tiers:
  - Tier 1: Feature Coverage (F01–F19, >=5 per feature, >=95 tests)
  - Tier 2: Boundary Value Analysis & Fault Injection (>=95 tests)
  - Tier 3: Pairwise Cross-Feature Interactions (>=20 tests)
  - Tier 4: Realistic Telemetry Forecasting Workloads (>=5 tests)

CLI Usage:
  python tests/e2e/run_e2e_tests.py
  python tests/e2e/run_e2e_tests.py --tier 1
  python tests/e2e/run_e2e_tests.py --tier 1 --feature F03
  python tests/e2e/run_e2e_tests.py --fast --verbose
  python tests/e2e/run_e2e_tests.py --json-report tests/e2e/e2e_summary.json
==============================================================================
"""

import argparse
from datetime import datetime, timezone
from enum import IntEnum
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Determine project root
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
# Ensure conftest is importable
import tests.e2e.conftest


class ExitCode(IntEnum):
    SUCCESS = 0
    TEST_FAILURE = 1
    CONFIG_ERROR = 2


FEATURE_NAMES: Dict[str, str] = {
    "F01": "Reversible Instance Normalization (RevIN)",
    "F02": "Target-Channel RevIN Denormalization",
    "F03": "Multi-Kernel Series Decomposition (MKSD)",
    "F04": "Direct Linear Trend Projection",
    "F05": "Direct Linear Seasonal Projection",
    "F06": "Temporal Patch Embedding",
    "F07": "Stacked Pre-LayerNorm TC-WavKAN Blocks",
    "F08": "Local 1D Depthwise Convolution",
    "F09": "Continuous Dyadic Wavelet Filter Bank",
    "F10": "C^inf Smooth Bounded Coordinate Mapping",
    "F11": "Dynamic Patch Positional Mixing",
    "F12": "DropKAN Stochastic Edge Regularization",
    "F13": "Scalable O(D*N) Inter-Patch Token Mixing",
    "F14": "Deep Cross-Channel Patch Mixer",
    "F15": "Adaptive Dual FFT Head (Time + Spectral)",
    "F16": "Instance-Adaptive Neural Router",
    "F17": "Asymptotic Linear Recovery (Proposition 1)",
    "F18": "Canonical CLPSO Swarm Optimizer",
    "F19": "Swarm Diversity Metric S(t)",
    "F20": "Bilevel HPO with Contiguous Surrogate Split",
    "F21": "Bijective 7D Search Space Embedding",
    "F22": "IEEE C57.91 / IEC 60076-7 Thermal ODE",
    "F23": "Winding Hot-Spot Temperature (HST) Calculation",
    "F24": "Arrhenius Relative Insulation Aging Rate",
    "F25": "Dynamic Thermal Rating (DTR) Alert Assessment",
    "F26": "Chronological Split & Leakage Prevention",
    "F27": "S / MS / M Multi-Task Standardization",
    "F28": "Canonical 5-Seed Randomization Suite",
    "F29": "Non-Parametric Hypothesis Testing Suite",
    "F30": "Comprehensive Baseline Model Registry",
    "F31": "Hardware Resource & Complexity Profiler",
    "F32": "LaTeX NCAA Article Generator",
    "F33": "Cover Letter & Ethics Declarations",
    "F34": "Multi-Tier Adversarial E2E Test Suite",
    "F35": "Strategic Risk Management & Decision Framework",
    "F36": "Novelty Red-Team & Prior-Art Audit",
}

TIER_CONFIG: Dict[int, Dict[str, Any]] = {
    1: {
        "dir_name": "tier1_feature_coverage",
        "name": "Tier 1: Feature Coverage (F01-F36)",
        "min_required": 95,
    },
    2: {
        "dir_name": "tier2_boundary_corner",
        "name": "Tier 2: Boundary & Corner Cases",
        "min_required": 95,
    },
    3: {
        "dir_name": "tier3_cross_feature",
        "name": "Tier 3: Pairwise Combinations",
        "min_required": 20,
    },
    4: {
        "dir_name": "tier4_real_world",
        "name": "Tier 4: Realistic Telemetry Forecasting Scenarios",
        "min_required": 5,
    },
}


class E2ESummaryPlugin:
    """Zero-dependency in-process Pytest plugin collecting test execution telemetry."""

    def __init__(self, target_tier: str, feature_filter: Optional[str] = None):
        self.target_tier = target_tier
        self.feature_filter = feature_filter
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.tests: Dict[str, Dict[str, Any]] = {}
        self.failures: List[Dict[str, Any]] = []

    def pytest_sessionstart(self, session: Any) -> None:
        self.start_time = time.time()

    def pytest_itemcollected(self, item: Any) -> None:
        nodeid = item.nodeid
        if nodeid not in self.tests:
            tier, feature = self._resolve_tier_and_feature(nodeid)
            fspath_str = ""
            if hasattr(item, "fspath"):
                fspath_str = str(Path(item.fspath).as_posix())
            self.tests[nodeid] = {
                "nodeid": nodeid,
                "file": fspath_str,
                "name": getattr(item, "name", nodeid.split("::")[-1]),
                "tier": tier,
                "feature": feature,
                "outcome": "collected",
                "duration": 0.0,
                "error": None,
            }

    def pytest_runtest_logreport(self, report: Any) -> None:
        nodeid = report.nodeid
        if nodeid not in self.tests:
            tier, feature = self._resolve_tier_and_feature(nodeid)
            fspath_str = ""
            if hasattr(report, "fspath"):
                fspath_str = str(Path(report.fspath).as_posix())
            self.tests[nodeid] = {
                "nodeid": nodeid,
                "file": fspath_str,
                "name": nodeid.split("::")[-1],
                "tier": tier,
                "feature": feature,
                "outcome": "passed",
                "duration": 0.0,
                "error": None,
            }

        rec = self.tests[nodeid]
        rec["duration"] += getattr(report, "duration", 0.0)

        if report.failed:
            rec["outcome"] = "failed"
            tb_str = ""
            if hasattr(report, "longreprtext") and report.longreprtext:
                tb_str = report.longreprtext
            elif report.longrepr:
                tb_str = str(report.longrepr)

            lines = [l for l in tb_str.strip().splitlines() if l.strip()]
            short_msg = lines[-1] if lines else "Unknown Failure"
            err_type = "AssertionError"
            for line in reversed(lines):
                if "Error:" in line or "Exception:" in line:
                    parts = line.split(":", 1)
                    err_type = parts[0].strip().split()[-1]
                    break

            fail_record = {
                "nodeid": nodeid,
                "tier": rec["tier"],
                "feature": rec["feature"],
                "phase": report.when,
                "duration": round(rec["duration"], 4),
                "error_type": err_type,
                "short_message": short_msg,
                "traceback": tb_str,
            }
            rec["error"] = fail_record
            self.failures.append(fail_record)

        elif report.skipped and rec["outcome"] != "failed":
            rec["outcome"] = "skipped"
        elif report.passed and report.when == "call":
            rec["outcome"] = "passed"

    def pytest_sessionfinish(self, session: Any, exitstatus: Any) -> None:
        self.end_time = time.time()

    @staticmethod
    def _resolve_tier_and_feature(nodeid: str) -> Tuple[Optional[int], Optional[str]]:
        tier = None
        for t_id, t_cfg in TIER_CONFIG.items():
            if t_cfg["dir_name"] in nodeid:
                tier = t_id
                break

        feature = None
        func_name = nodeid.split("::")[-1]
        m_feat = re.search(r"(?:^|[_\b])(?:f|feature|b)(\d{1,2})(?:$|[_\b])", func_name, re.IGNORECASE)
        if not m_feat:
            m_feat = re.search(r"[_\b/](?:f|feature|b)(\d{1,2})[_\b]", nodeid, re.IGNORECASE)
        if m_feat:
            feat_num = int(m_feat.group(1))
            if 1 <= feat_num <= 36:
                feature = f"F{feat_num:02d}"

        return tier, feature


def normalize_feature_arg(feat: Optional[str]) -> Optional[str]:
    """Normalizes feature CLI argument into 'F01'..'F36' format."""
    if not feat:
        return None
    cleaned = feat.strip().upper()
    if cleaned.startswith("F"):
        cleaned = cleaned[1:]
    try:
        val = int(cleaned)
        if 1 <= val <= 36:
            return f"F{val:02d}"
    except ValueError:
        pass
    raise ValueError(f"Invalid feature argument '{feat}'. Expected integer 1-36 or F01-F36.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Master E2E Test Suite Runner for PSO-TCWavKAN (NCAA Q1 Verification)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--tier",
        "-t",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="Select specific test tier (1, 2, 3, 4) or 'all'",
    )
    parser.add_argument(
        "--feature",
        "-f",
        type=str,
        default=None,
        help="Filter execution to specific feature (e.g. 1, 03, F03)",
    )
    parser.add_argument(
        "--json-report",
        type=str,
        default=str(ROOT / "tests" / "e2e" / "e2e_summary.json"),
        help="File path to save the structured JSON summary",
    )
    parser.add_argument(
        "--fast",
        "--smoke",
        action="store_true",
        help="Run in fast smoke mode (smaller horizons, 1 epoch)",
    )
    parser.add_argument(
        "--fail-fast",
        "-x",
        action="store_true",
        help="Stop on first test failure",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose pytest output",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Minimal pytest console output",
    )
    parser.add_argument(
        "--keyword",
        "-k",
        type=str,
        default=None,
        help="Custom pytest keyword expression filter",
    )
    parser.add_argument(
        "--tb",
        choices=["auto", "long", "short", "line", "native", "no"],
        default="short",
        help="Traceback print mode",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Collect and report tests without executing them",
    )
    parser.add_argument(
        "--min-tier1",
        type=int,
        default=None,
        help="Assert minimum passed tests required in Tier 1",
    )
    parser.add_argument(
        "--min-tier2",
        type=int,
        default=None,
        help="Assert minimum passed tests required in Tier 2",
    )
    parser.add_argument(
        "--min-tier3",
        type=int,
        default=None,
        help="Assert minimum passed tests required in Tier 3",
    )
    parser.add_argument(
        "--min-tier4",
        type=int,
        default=None,
        help="Assert minimum passed tests required in Tier 4",
    )
    parser.add_argument(
        "--min-total",
        type=int,
        default=None,
        help="Assert minimum total passed tests across all tiers",
    )
    return parser


def run_e2e_suite(
    tier: str = "all",
    feature: Optional[str] = None,
    json_report_path: Optional[str] = None,
    fast: bool = False,
    fail_fast: bool = False,
    verbose: bool = False,
    quiet: bool = False,
    keyword: Optional[str] = None,
    tb: str = "short",
    dry_run: bool = False,
    min_tier1: Optional[int] = None,
    min_tier2: Optional[int] = None,
    min_tier3: Optional[int] = None,
    min_tier4: Optional[int] = None,
    min_total: Optional[int] = None,
) -> Tuple[ExitCode, Dict[str, Any]]:
    """
    Programmatic API to execute the E2E test suite.
    Returns (ExitCode, summary_dict).
    """
    e2e_root = ROOT / "tests" / "e2e"
    if not e2e_root.exists():
        print(f"Error: E2E test directory does not exist at '{e2e_root}'", file=sys.stderr)
        return ExitCode.CONFIG_ERROR, {}

    try:
        norm_feat = normalize_feature_arg(feature)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return ExitCode.CONFIG_ERROR, {}

    target_dirs = []
    if tier == "all":
        target_dirs = [e2e_root / t_cfg["dir_name"] for t_cfg in TIER_CONFIG.values()]
    else:
        t_id = int(tier)
        target_dirs = [e2e_root / TIER_CONFIG[t_id]["dir_name"]]

    existing_targets = [d for d in target_dirs if d.exists()]
    if not existing_targets:
        print(f"Error: None of the target tier directories exist: {target_dirs}", file=sys.stderr)
        return ExitCode.CONFIG_ERROR, {}

    # If specific feature requested in Tier 1, check if direct feature file exists
    pytest_targets = [str(d) for d in existing_targets]
    if norm_feat and (tier in ("1", "all")):
        feat_int = int(norm_feat[1:])
        feat_pattern = f"test_f{feat_int:02d}_*.py"
        tier1_dir = e2e_root / "tier1_feature_coverage"
        if tier1_dir.exists():
            matched_files = list(tier1_dir.glob(feat_pattern))
            if matched_files and tier == "1":
                pytest_targets = [str(f) for f in matched_files]

    pytest_args = list(pytest_targets)
    if verbose:
        pytest_args.append("-v")
    elif quiet:
        pytest_args.append("-q")
    if fail_fast:
        pytest_args.append("-x")
    if dry_run:
        pytest_args.append("--collect-only")
    pytest_args.extend(["--tb", tb])

    # Keyword / feature filtering
    k_parts = []
    if norm_feat and not (tier == "1" and len(pytest_targets) == 1 and norm_feat.lower() in pytest_targets[0].lower()):
        feat_num = int(norm_feat[1:])
        k_parts.append(f"(f{feat_num:02d} or f{feat_num} or feature_{feat_num:02d})")
    if keyword:
        k_parts.append(f"({keyword})")
    if k_parts:
        pytest_args.extend(["-k", " and ".join(k_parts)])

    if fast:
        os.environ["PSO_E2E_FAST"] = "1"
        pytest_args.extend(["-m", "not slow"])

    # Instantiate telemetry plugin
    plugin = E2ESummaryPlugin(target_tier=tier, feature_filter=norm_feat)
    raw_exit_code = pytest.main(pytest_args, plugins=[plugin])

    total_count = len(plugin.tests)
    passed_count = sum(1 for t in plugin.tests.values() if t["outcome"] == "passed")
    failed_count = sum(1 for t in plugin.tests.values() if t["outcome"] == "failed")
    skipped_count = sum(1 for t in plugin.tests.values() if t["outcome"] == "skipped")
    collected_count = total_count
    total_duration = max(0.0, plugin.end_time - plugin.start_time)

    # Pytest raw exit code mapping:
    # 0 = OK, 1 = Tests failed, 2 = Interrupted, 3 = Internal error, 4 = Usage error, 5 = No tests collected
    if raw_exit_code == 0:
        overall_status = "PASSED"
        final_code = ExitCode.SUCCESS
    elif raw_exit_code == 5 and total_count == 0:
        overall_status = "NO_TESTS_FOUND"
        final_code = ExitCode.CONFIG_ERROR
    elif raw_exit_code in (2, 3, 4):
        overall_status = "CONFIG_OR_USAGE_ERROR"
        final_code = ExitCode.CONFIG_ERROR
    else:
        overall_status = "FAILED"
        final_code = ExitCode.TEST_FAILURE

    # Tier breakdown
    tier_breakdown = {}
    meets_thresholds = True
    for t_id, t_cfg in TIER_CONFIG.items():
        t_tests = [t for t in plugin.tests.values() if t["tier"] == t_id]
        t_tot = len(t_tests)
        t_pass = sum(1 for t in t_tests if t["outcome"] == "passed")
        t_fail = sum(1 for t in t_tests if t["outcome"] == "failed")
        t_skip = sum(1 for t in t_tests if t["outcome"] == "skipped")
        t_coll = t_tot
        t_dur = sum(t["duration"] for t in t_tests)

        t_min = t_cfg["min_required"]
        if t_id == 1 and min_tier1 is not None:
            t_min = min_tier1
        elif t_id == 2 and min_tier2 is not None:
            t_min = min_tier2
        elif t_id == 3 and min_tier3 is not None:
            t_min = min_tier3
        elif t_id == 4 and min_tier4 is not None:
            t_min = min_tier4

        is_met = None
        if not dry_run and tier in ("all", str(t_id)):
            is_met = t_pass >= t_min
            if not is_met:
                meets_thresholds = False
        elif dry_run and tier in ("all", str(t_id)):
            is_met = t_tot >= t_min

        tier_breakdown[t_cfg["dir_name"]] = {
            "tier_id": t_id,
            "name": t_cfg["name"],
            "total": t_tot,
            "collected": t_coll,
            "passed": t_pass,
            "failed": t_fail,
            "skipped": t_skip,
            "duration_seconds": round(t_dur, 3),
            "threshold_required": t_min,
            "threshold_met": is_met,
        }

    if not dry_run and min_total is not None and passed_count < min_total:
        meets_thresholds = False
    elif dry_run and min_total is not None and total_count < min_total:
        meets_thresholds = False

    # Features summary
    features_summary = {}
    for f_id, f_name in FEATURE_NAMES.items():
        f_tests = [t for t in plugin.tests.values() if t["feature"] == f_id]
        f_tot = len(f_tests)
        f_pass = sum(1 for t in f_tests if t["outcome"] == "passed")
        f_status = "NOT_TESTED" if f_tot == 0 else ("COLLECTED" if dry_run else ("PASSED" if f_pass == f_tot else "FAILED"))
        features_summary[f_id] = {
            "name": f_name,
            "total_count": f_tot,
            "passed_count": f_pass,
            "status": f_status,
        }

    # Torch & CUDA environment detection
    torch_version = "not_installed"
    cuda_available = False
    try:
        import torch
        torch_version = torch.__version__
        cuda_available = torch.cuda.is_available()
    except ImportError:
        pass

    summary = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python_version": platform.python_version(),
            "pytest_version": pytest.__version__,
            "platform": platform.platform(),
            "torch_version": torch_version,
            "cuda_available": cuda_available,
        },
        "execution_summary": {
            "overall_status": overall_status,
            "exit_code": int(final_code),
            "total_tests": total_count,
            "collected": collected_count,
            "passed": passed_count,
            "failed": failed_count,
            "skipped": skipped_count,
            "total_duration_seconds": round(total_duration, 3),
            "meets_minimum_thresholds": meets_thresholds,
        },
        "configuration": {
            "tier_requested": tier,
            "feature_filter": norm_feat,
            "fast_mode": fast,
            "target_directories": [str(d.as_posix()) for d in existing_targets],
        },
        "tier_breakdown": tier_breakdown,
        "features_summary": features_summary,
        "failures": plugin.failures,
        "test_details": list(plugin.tests.values()),
    }

    if json_report_path:
        out_p = Path(json_report_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if not quiet:
            print(f"\n[E2E Runner] Summary report written to: {out_p}")

    return final_code, summary


def print_console_scorecard(summary: Dict[str, Any]) -> None:
    """Prints a clean ASCII summary scorecard to stdout."""
    exec_s = summary["execution_summary"]
    print("\n" + "=" * 78)
    print(f"  PSO-TCWavKAN E2E TEST SCORECARD — NCAA Q1 PEER REVIEW VALIDATION")
    print("=" * 78)
    print(f"  Overall Status : {exec_s['overall_status']}")
    print(f"  Exit Code      : {exec_s['exit_code']}")
    print(f"  Total Tests    : {exec_s['total_tests']}")
    if exec_s.get("collected", 0) > 0 and exec_s.get("passed", 0) == 0 and exec_s.get("failed", 0) == 0:
        print(f"  Collected      : {exec_s['collected']} (Dry Run)")
    else:
        print(f"  Passed         : {exec_s['passed']}")
        print(f"  Failed         : {exec_s['failed']}")
        print(f"  Skipped        : {exec_s['skipped']}")
    print(f"  Duration       : {exec_s['total_duration_seconds']:.2f} s")
    print("-" * 78)
    print("  Tier Breakdown:")
    for tier_dir, t_data in summary["tier_breakdown"].items():
        met_str = ""
        if t_data["threshold_met"] is True:
            met_str = f" [Met >= {t_data['threshold_required']}]"
        elif t_data["threshold_met"] is False:
            met_str = f" [FAILED: Required >= {t_data['threshold_required']}]"
        print(f"    - {t_data['name']:<48}: {t_data['passed']}/{t_data['total']} passed ({t_data['duration_seconds']}s){met_str}")

    if summary["failures"]:
        print("-" * 78)
        print(f"  Failures Encountered ({len(summary['failures'])}):")
        for idx, f in enumerate(summary["failures"], start=1):
            print(f"    {idx}. [{f.get('tier') or '?'}|{f.get('feature') or '?'}] {f['nodeid']}")
            print(f"       Phase: {f['phase']} | Error: {f['error_type']} - {f['short_message']}")

    print("=" * 78 + "\n")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    exit_code, summary = run_e2e_suite(
        tier=args.tier,
        feature=args.feature,
        json_report_path=args.json_report,
        fast=args.fast,
        fail_fast=args.fail_fast,
        verbose=args.verbose,
        quiet=args.quiet,
        keyword=args.keyword,
        tb=args.tb,
        dry_run=args.dry_run,
        min_tier1=args.min_tier1,
        min_tier2=args.min_tier2,
        min_tier3=args.min_tier3,
        min_tier4=args.min_tier4,
        min_total=args.min_total,
    )

    if not args.quiet and summary:
        print_console_scorecard(summary)

    sys.exit(int(exit_code))


if __name__ == "__main__":
    main()
