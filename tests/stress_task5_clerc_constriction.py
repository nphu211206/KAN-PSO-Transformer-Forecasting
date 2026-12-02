# -*- coding: utf-8 -*-
"""
EMPIRICAL CHALLENGER TEST 5: Stress-testing Clerc Constriction Factor & Swarm Stability.

Tasks:
1. Verify closed-form calculation:
   chi = 2 / |2 - phi - sqrt(phi^2 - 4*phi)| with phi = 4.1.
   Determine exact algebraic form and 5-decimal value: 0.72984.
2. Mathematically evaluate dynamic system eigenvalues and spectral radius rho(M) = sqrt(chi).
3. Empirically simulate 100,000-step velocity trajectories to verify bounded convergence.
4. Contrast against unconstrained PSO explosion.
"""

import math
from decimal import Decimal, getcontext
import numpy as np


def test_closed_form_calculation():
    print("=" * 70)
    print("TASK 5.1: High-Precision Evaluation of Clerc Constriction Factor chi")
    print("=" * 70)

    # Set Decimal precision to 50 digits
    getcontext().prec = 50

    phi_d = Decimal('4.1')
    radicand_d = phi_d**2 - Decimal('4') * phi_d
    print(f"Radicand (phi^2 - 4*phi): {radicand_d}")
    assert radicand_d == Decimal('0.41'), f"Radicand failed: {radicand_d}"

    sqrt_radicand_d = radicand_d.sqrt()
    denom_d = abs(Decimal('2') - phi_d - sqrt_radicand_d)
    chi_d = Decimal('2') / denom_d

    print(f"50-digit precision chi:  {chi_d}")
    print(f"5-decimal rounded value: {chi_d:.5f}")
    assert f"{chi_d:.5f}" == "0.72984", f"Rounded chi is not 0.72984: {chi_d:.5f}"

    # Algebraic simplification:
    # chi = 2 / (2.1 + sqrt(0.41)) = 2 * (2.1 - sqrt(0.41)) / (2.1^2 - 0.41)
    # 2.1^2 - 0.41 = 4.41 - 0.41 = 4.0
    # chi = 2 * (2.1 - sqrt(0.41)) / 4.0 = (2.1 - sqrt(0.41)) / 2.0 = 1.05 - 0.5 * sqrt(0.41)
    alg_chi = 1.05 - 0.5 * math.sqrt(0.41)
    print(f"Exact Algebraic Form:    chi = 1.05 - 0.5 * sqrt(0.41)")
    print(f"Algebraic evaluation:    {alg_chi:.10f}")
    assert abs(float(chi_d) - alg_chi) < 1e-15, "Algebraic formula does not match Decimal calculation!"

    print(">>> PASS: chi is algebraically exact and rounds to 0.72984 to 5 decimal places.")


def test_eigenvalue_stability_proof():
    print("\n" + "=" * 70)
    print("TASK 5.2: Eigenvalue and Spectral Radius Stability Proof")
    print("=" * 70)

    phi = 4.1
    chi = 2.0 / abs(2.0 - phi - math.sqrt(phi**2 - 4 * phi))

    # Dynamic system transition matrix:
    # [v_{t+1}]   [ chi      -chi*phi ] [v_t]
    # [x_{t+1}] = [ chi    1 - chi*phi] [x_t]
    M = np.array([
        [chi, -chi * phi],
        [chi, 1.0 - chi * phi]
    ])

    eigenvalues, eigenvectors = np.linalg.eig(M)
    lambda1, lambda2 = eigenvalues[0], eigenvalues[1]

    print(f"Transition Matrix M:\n{M}")
    print(f"\nEigenvalues of M:")
    print(f"  lambda_1 = {lambda1.real:.6f} + {lambda1.imag:.6f}j")
    print(f"  lambda_2 = {lambda2.real:.6f} + {lambda2.imag:.6f}j")

    mag1 = abs(lambda1)
    mag2 = abs(lambda2)
    spectral_radius = max(mag1, mag2)

    print(f"\nEigenvalue Magnitudes:")
    print(f"  |lambda_1| = {mag1:.6f}")
    print(f"  |lambda_2| = {mag2:.6f}")
    print(f"  Theoretical sqrt(chi) = {math.sqrt(chi):.6f}")

    assert abs(mag1 - math.sqrt(chi)) < 1e-6, "Eigenvalue magnitude does not match sqrt(chi)"
    assert spectral_radius < 1.0, f"Spectral radius >= 1: {spectral_radius}"

    print(f"\nSpectral Radius rho(M): {spectral_radius:.6f} < 1.000000")
    print(f"Damping Contraction Rate: Every step contracts state norm by ~{1.0 - spectral_radius:.2%}")
    print(">>> PASS: Spectral radius is strictly less than 1, mathematically guaranteeing bounded trajectories.")


def test_stochastic_trajectory_simulation():
    print("\n" + "=" * 70)
    print("TASK 5.3: 100,000-Step Adversarial Trajectory Stress Simulation")
    print("=" * 70)

    np.random.seed(42)
    steps = 100000

    phi = 4.1
    chi = 2.0 / abs(2.0 - phi - math.sqrt(phi**2 - 4 * phi))
    c = 4.1

    # Simulate Clerc-constrained particle
    x_clerc = 100.0  # Initial displaced position
    v_clerc = 50.0   # Initial high velocity
    p_best = 0.0     # Target optimum
    max_v_clerc = 0.0

    # Simulate Unconstrained standard PSO (w=1.0, c=4.1)
    x_uncon = 100.0
    v_uncon = 50.0

    v_history_clerc = []
    v_history_uncon = []

    exploded_step = None

    for t in range(steps):
        r = np.random.uniform(0.0, 1.0)

        # Clerc update
        v_clerc = chi * (v_clerc + c * r * (p_best - x_clerc))
        x_clerc = x_clerc + v_clerc
        max_v_clerc = max(max_v_clerc, abs(v_clerc))

        # Unconstrained update
        if exploded_step is None:
            v_uncon = 1.0 * v_uncon + c * r * (p_best - x_uncon)
            x_uncon = x_uncon + v_uncon
            if abs(v_uncon) > 1e10 or math.isnan(v_uncon):
                exploded_step = t + 1

    print(f"Simulation across {steps:,} stochastic steps:")
    print(f"  Clerc-Constrained PSO:")
    print(f"    Maximum velocity |v_t| reached: {max_v_clerc:.4f}")
    print(f"    Final velocity at step {steps:,}:  {abs(v_clerc):.4e}")
    print(f"    Final position at step {steps:,}:  {abs(x_clerc):.4e}")
    print(f"    Status: STRICTLY BOUNDED & STABLE (Damped around optimum)")

    print(f"\n  Unconstrained Standard PSO:")
    print(f"    Status: CATASTROPHIC EXPLOSION to infinity at step {exploded_step}!")

    assert not math.isnan(v_clerc), "Clerc velocity produced NaN"
    assert not math.isinf(v_clerc), "Clerc velocity produced Inf"
    assert max_v_clerc < 1e5, f"Clerc velocity exploded: {max_v_clerc}"
    assert exploded_step is not None and exploded_step < 500, "Unconstrained PSO failed to explode as expected!"

    print(">>> PASS: Clerc constriction factor prevents swarm explosion and guarantees bounded trajectories.")


if __name__ == '__main__':
    test_closed_form_calculation()
    test_eigenvalue_stability_proof()
    test_stochastic_trajectory_simulation()
    print("\n" + "=" * 70)
    print("ALL CLERC CONSTRICTION ADVERSARIAL STRESS TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)
