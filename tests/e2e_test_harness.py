# -*- coding: utf-8 -*-
"""
==============================================================================
e2e_test_harness.py — Master End-to-End Test Suite Runner & Evaluator
==============================================================================
Executes and coordinates opaque-box verification across all 4 E2E testing tiers:
  - Tier 1: Feature Coverage (67 tests, >=5 per feature across 13 features)
  - Tier 2: Boundary & Corner Cases (67 tests, extreme horizons & values)
  - Tier 3: Pairwise Cross-Feature Interactions (17 tests)
  - Tier 4: Real-World Forecasting Scenarios (8 realistic ETTh1/ETTh2 runs)

Total Target: >= 153 tests. Total in this suite: 159 tests.

CLI Usage:
  python tests/e2e_test_harness.py --all
  python tests/e2e_test_harness.py --tier 1
  python tests/e2e_test_harness.py --tier 2
  python tests/e2e_test_harness.py --tier 3
  python tests/e2e_test_harness.py --tier 4
  python tests/e2e_test_harness.py --verbose
==============================================================================
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


TIER_FILES = {
    1: ROOT / "tests" / "tier1_feature_coverage.py",
    2: ROOT / "tests" / "tier2_boundary_corner.py",
    3: ROOT / "tests" / "tier3_cross_feature.py",
    4: ROOT / "tests" / "tier4_real_world.py",
    5: ROOT / "tests" / "tier5_adversarial.py",
}

TIER_NAMES = {
    1: "Tier 1: Feature Coverage (F01-F13, >=5 per feature)",
    2: "Tier 2: Boundary & Corner Cases (BVA & Extremes)",
    3: "Tier 3: Pairwise Cross-Feature Interactions",
    4: "Tier 4: Real-World Scenarios (ETTh1/ETTh2 Full Runs)",
    5: "Tier 5: Adversarial Coverage Hardening & Mathematical Stress",
}

TIER_MINIMUMS = {
    1: 65,
    2: 65,
    3: 15,
    4: 8,
    5: 14,
}


def log_banner(title: str, char: str = "=") -> None:
    print("\n" + char * 80)
    print(f"  {title}")
    print(char * 80)


def run_tier(tier_id: int, verbose: bool = False) -> Dict[str, object]:
    """
    Run a specific test tier and capture execution statistics.
    """
    tier_file = TIER_FILES[tier_id]
    if not tier_file.exists():
        return {
            "tier": tier_id,
            "status": "MISSING",
            "passed": 0,
            "failed": 0,
            "duration": 0.0,
            "file": str(tier_file),
        }

    args = [str(tier_file), "-q"]
    if verbose:
        args.append("-v")

    start_time = time.time()
    exit_code = pytest.main(args)
    duration = time.time() - start_time

    status = "PASSED" if exit_code == 0 else "FAILED"
    return {
        "tier": tier_id,
        "name": TIER_NAMES[tier_id],
        "status": status,
        "exit_code": int(exit_code),
        "duration": duration,
        "file": str(tier_file),
    }


def run_all_tiers(verbose: bool = False) -> int:
    """
    Executes all 4 tiers in sequence and prints a comprehensive scorecard.
    """
    log_banner("MASTER E2E VERIFICATION HARNESS — KAN_PSO_PROJECT")
    print(f"  Target Root Directory: {ROOT}")
    print(f"  Total Tiers Targeted: 5 (Tiers 1-5)")
    print(f"  Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")

    tier_results = []
    overall_exit_code = 0
    total_start = time.time()

    for tier_id in sorted(TIER_FILES.keys()):
        log_banner(f"EXECUTING {TIER_NAMES[tier_id]}", char="-")
        res = run_tier(tier_id, verbose=verbose)
        tier_results.append(res)
        if res["exit_code"] != 0:
            overall_exit_code = 1

    total_duration = time.time() - total_start

    # Print Summary Scorecard
    log_banner("E2E TEST EXECUTION SUMMARY SCORECARD")
    print(f"{'Tier':<8} | {'Description':<50} | {'Status':<10} | {'Duration'}")
    print("-" * 80)

    for r in tier_results:
        print(f"Tier {r['tier']:<3} | {r['name']:<50} | {r['status']:<10} | {r['duration']:.2f}s")

    print("-" * 80)
    overall_status = "ALL TIERS PASSED (100% SUCCESS)" if overall_exit_code == 0 else "FAILURES DETECTED"
    print(f"Overall Status   : {overall_status}")
    print(f"Total Execution  : {total_duration:.2f} seconds")
    print("=" * 80 + "\n")

    return overall_exit_code


def main() -> None:
    parser = argparse.ArgumentParser(description="Master E2E Test Suite Runner for KAN-PSO Project")
    parser.add_argument("--tier", type=int, choices=[1, 2, 3, 4, 5], help="Run a specific test tier (1-5)")
    parser.add_argument("--all", action="store_true", default=True, help="Run all 5 tiers (default: True)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose pytest output")
    args = parser.parse_args()

    if args.tier:
        res = run_tier(args.tier, verbose=args.verbose)
        sys.exit(res["exit_code"])
    else:
        exit_code = run_all_tiers(verbose=args.verbose)
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
