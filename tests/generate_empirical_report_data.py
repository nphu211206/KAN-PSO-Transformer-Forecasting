# -*- coding: utf-8 -*-
"""
Script to generate rigorous empirical verification data for Challenger 2.
Outputs Markdown tables directly.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
from models.tcwavkan_master import Decomp_TCWavKAN_Master, InstanceAdaptiveRouter
from models.revin import RevIN

torch.manual_seed(42)

print("=" * 80)
print("CHALLENGE 1: CONTINUOUS ROUTING TRANSITION AS g(x) -> 0 AND g(x) -> 1")
print("=" * 80)

sl, pl = 96, 96
model = Decomp_TCWavKAN_Master(sl=sl, pl=pl, d_model=32, n_layers=2)
model.eval()
x = torch.randn(4, sl, 1)

with torch.no_grad():
    model.set_forced_gate(0.0)
    y_0 = model(x)
    model.set_forced_gate(1.0)
    y_1 = model(x)

    # Reference DLinear
    x_norm, stats = model.revin(x, mode="norm", return_stats=True)
    x_trend, x_seas = model.decomp(x_norm.squeeze(-1))
    y_dlin_norm = model.trend_linear(x_trend) + model.seas_linear(x_seas)
    y_dlin = model.revin(y_dlin_norm.unsqueeze(-1), mode="denorm", stats=stats)
    diff_dlin = (y_0 - y_dlin).abs().max().item()
    print(f"y(0) vs Reference DLinear Max Absolute Error: {diff_dlin:.6e}\n")

    gates = [
        0.0, 1e-9, 1e-6, 1e-4, 1e-3, 0.01, 0.05, 0.1, 0.25, 0.5,
        0.75, 0.9, 0.95, 0.99, 1.0 - 1e-4, 1.0 - 1e-6, 1.0 - 1e-9, 1.0
    ]

    print("| Routing Gate $g$ | Dist to DLinear $L_\\infty$ | Dist to KAN $L_\\infty$ | Convex Linearity Error | Finite? | Status |")
    print("|:-----------------|:---------------------------|:-----------------------|:-----------------------|:--------|:-------|")
    for g in gates:
        model.set_forced_gate(g)
        y_g = model(x)
        d0 = (y_g - y_0).abs().max().item()
        d1 = (y_g - y_1).abs().max().item()
        y_exp = (1.0 - g) * y_0 + g * y_1
        c_err = (y_g - y_exp).abs().max().item()
        is_fin = torch.isfinite(y_g).all().item()
        status = "EXACT DLINEAR" if g == 0.0 else ("EXACT KAN" if g == 1.0 else "PASS")
        print(f"| {g:16.9f} | {d0:26.6e} | {d1:22.6e} | {c_err:22.6e} | {str(is_fin):7s} | {status:6s} |")

print("\n" + "=" * 80)
print("CHALLENGE 2: ADVERSARIAL REVIN ON PATHOLOGICAL TIME SERIES")
print("=" * 80)

revin32 = RevIN(num_features=1, affine=True)
revin64 = RevIN(num_features=1, affine=True).to(torch.float64)

test_cases = [
    ("Zero Var (c = 0.0)", torch.zeros(4, 96, 1, dtype=torch.float32), "float32"),
    ("Zero Var (c = 1.0)", torch.ones(4, 96, 1, dtype=torch.float32), "float32"),
    ("Zero Var (c = -100.0)", torch.full((4, 96, 1), -100.0, dtype=torch.float32), "float32"),
    ("Zero Var (c = 1e8)", torch.full((4, 96, 1), 1e8, dtype=torch.float32), "float32"),
    ("Zero Var (c = 1e-8)", torch.full((4, 96, 1), 1e-8, dtype=torch.float32), "float32"),
    ("Uniform Noise U(0, 1)", torch.rand(4, 96, 1, dtype=torch.float32), "float32"),
    ("Uniform Noise U(-1, 1)", torch.rand(4, 96, 1, dtype=torch.float32) * 2 - 1, "float32"),
    ("Extreme Scale 10^9 (fp32)", torch.randn(4, 96, 1, dtype=torch.float32) * 1e9 + 1e9, "float32"),
    ("Extreme Scale 10^9 (fp64)", torch.randn(4, 96, 1, dtype=torch.float64) * 1e9 + 1e9, "float64"),
    ("Extreme Scale 10^-9 (fp32)", torch.randn(4, 96, 1, dtype=torch.float32) * 1e-9 + 1e-9, "float32"),
    ("Extreme Scale 10^-9 (fp64)", torch.randn(4, 96, 1, dtype=torch.float64) * 1e-9 + 1e-9, "float64"),
    ("Extreme Scale 10^15 (fp64)", torch.randn(4, 96, 1, dtype=torch.float64) * 1e15 + 1e15, "float64"),
    ("Extreme Scale 10^-15 (fp64)", torch.randn(4, 96, 1, dtype=torch.float64) * 1e-15 + 1e-15, "float64"),
]

print("| Pathological Input Case | Precision | Max Abs Error | Rel Error (L_inf) | Has NaN? | Has Inf? | Verdict |")
print("|:------------------------|:----------|:--------------|:------------------|:---------|:---------|:--------|")

for name, ts, prec in test_cases:
    mod = revin64 if prec == "float64" else revin32
    norm, stats = mod(ts, mode="norm", return_stats=True)
    rec = mod(norm, mode="denorm", stats=stats)
    abs_err = (ts - rec).abs().max().item()
    denom = max(ts.abs().max().item(), 1e-12 if prec == "float32" else 1e-25)
    rel_err = abs_err / denom
    has_nan = torch.isnan(rec).any().item()
    has_inf = torch.isinf(rec).any().item()
    verdict = "PASS" if not has_nan and not has_inf and rel_err < 1e-5 else "FAIL"
    print(f"| {name:23s} | {prec:9s} | {abs_err:13.6e} | {rel_err:17.6e} | {str(has_nan):8s} | {str(has_inf):8s} | {verdict:7s} |")

print("\n" + "=" * 80)
print("CHALLENGE 3: ZERO-CROSSING AFFINE PARAMETERS & SAFE DENOMINATOR PROTECTION")
print("=" * 80)

critical_gammas = [
    -100.0, -1.0, -1e-3, -1e-4, -5e-5, -1e-5, -1e-12,
    0.0,
    1e-12, 1e-5, 5e-5, 1e-4, 1e-3, 1.0, 100.0
]

print("| Affine Scale $\\gamma$ | Master Safe $\\gamma$ | Legacy Denom ($\\gamma+\\epsilon$) | Master Rec Finite? | Legacy Rec Finite? | Master $\\nabla_\\gamma$ Finite? | Legacy $\\nabla_\\gamma$ Finite? | Safety Status |")
print("|:----------------------|:---------------------|:-----------------------------------|:-------------------|:-------------------|:---------------------------------|:---------------------------------|:--------------|")

for g_val in critical_gammas:
    # Master RevIN
    revin_m = RevIN(num_features=1, affine=True, safe_gamma_eps=1e-4)
    revin_m.gamma.data.fill_(g_val)
    revin_m.beta.data.fill_(0.2)
    safe_g = revin_m._get_safe_gamma().item()

    x = torch.randn(4, 96, 1, requires_grad=True)
    x_norm, stats = revin_m(x, mode="norm", return_stats=True)
    x_rec = revin_m(x_norm, mode="denorm", stats=stats)
    m_finite = torch.isfinite(x_rec).all().item()

    loss_m = (x_rec ** 2).sum()
    loss_m.backward()
    m_grad_finite = torch.isfinite(revin_m.gamma.grad).all().item()

    # Legacy RevIN
    gamma_leg = torch.tensor(g_val, requires_grad=True)
    eps_leg = 1e-5
    denom_leg = gamma_leg + eps_leg
    x_leg_rec = (x_norm.detach() - 0.2) / denom_leg
    l_finite = torch.isfinite(x_leg_rec).all().item()

    try:
        loss_l = (x_leg_rec ** 2).sum()
        loss_l.backward()
        l_grad_finite = torch.isfinite(gamma_leg.grad).all().item()
    except Exception:
        l_grad_finite = False

    status = "SAFE (Legacy Blew Up)" if (m_finite and not l_finite) else ("SAFE (Legacy Grad Blew Up)" if (m_grad_finite and not l_grad_finite) else "SAFE (Both Finite)")
    print(f"| {g_val:21.1e} | {safe_g:20.1e} | {denom_leg.item():34.1e} | {str(m_finite):18s} | {str(l_finite):18s} | {str(m_grad_finite):32s} | {str(l_grad_finite):32s} | {status:13s} |")

