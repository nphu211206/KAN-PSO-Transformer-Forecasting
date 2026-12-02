# -*- coding: utf-8 -*-
"""
Unified Empirical Challenger 2 Stress Test Suite Runner.
Executes all 5 adversarial challenge tasks and verifies zero failures.
"""

import subprocess
import sys
import os

SCRIPTS = [
    "tests/stress_task1_prop1.py",
    "tests/stress_task2_revin.py",
    "tests/stress_task3_theorem1_flops.py",
    "tests/stress_task4_wavelet_admissibility.py",
    "tests/stress_task5_clerc_constriction.py",
]

def main():
    print("=" * 80)
    print("STARTING UNIFIED EMPIRICAL CHALLENGER 2 VERIFICATION HARNESS")
    print("=" * 80)

    all_passed = True
    results = {}

    for script in SCRIPTS:
        print(f"\n[RUNNING] {script}...")
        res = subprocess.run([sys.executable, script], capture_output=True, text=True)
        if res.returncode == 0:
            print(f"[PASSED] {script}")
            results[script] = ("PASS", res.stdout)
        else:
            print(f"[FAILED] {script}")
            print("STDOUT:\n", res.stdout)
            print("STDERR:\n", res.stderr)
            results[script] = ("FAIL", res.stderr)
            all_passed = False

    print("\n" + "=" * 80)
    print("SUMMARY OF ALL 5 ADVERSARIAL CHALLENGE TASKS:")
    print("=" * 80)
    for script, (status, _) in results.items():
        print(f"  {script:<45} : {status}")

    if all_passed:
        print("\nOVERALL VERDICT: ALL 5 THEORETICAL STRESS TESTS PASSED EMPIRICALLY.")
        sys.exit(0)
    else:
        print("\nOVERALL VERDICT: ONE OR MORE TESTS FAILED.")
        sys.exit(1)

if __name__ == '__main__':
    main()
