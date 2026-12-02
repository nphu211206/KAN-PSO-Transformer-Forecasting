# -*- coding: utf-8 -*-
"""
tests/e2e/tier1_feature_coverage/test_f01_inventory_modular.py
Tier 1 Feature Coverage: Feature F01 — Codebase Inventory & Modularization.

Validates:
  1. Modular package layout and __init__.py presence.
  2. Backward compatibility aliases (Decomp_TCWavKAN_Master, TCWavKANBlock_Master).
  3. Zero dead corrupt dumps or temporary files in source packages and workspace.
  4. Public API import integrity without circular references or errors.
  5. Adaptive model factory conftest fixture contract.
  6. Model instantiation with default parameters.
"""

import importlib
import os
import sys
from pathlib import Path
import pytest
import torch
import torch.nn as nn


def test_f01_01_modular_package_layout_and_init():
    """Verify all mandatory package directories exist and contain valid __init__.py files."""
    required_dirs = ["models", "optim", "pipeline", "scripts", "tests"]
    for d in required_dirs:
        assert os.path.isdir(d), f"Missing required directory: {d}"

    package_dirs = ["models", "optim", "pipeline"]
    for pkg in package_dirs:
        init_file = os.path.join(pkg, "__init__.py")
        assert os.path.isfile(init_file), f"Missing __init__.py in package: {pkg}"
        assert os.path.getsize(init_file) > 0, f"Empty __init__.py in package: {pkg}"


def test_f01_02_backward_compatibility_aliases():
    """Verify backward compatibility aliases resolve cleanly to nn.Module subclasses."""
    import models.pso_tcwavkan as pso_mod
    import models.tcwavkan_master as legacy_mod

    assert hasattr(pso_mod, "PSOTCWavKAN"), "Missing PSOTCWavKAN in models.pso_tcwavkan"
    assert hasattr(pso_mod, "Decomp_TCWavKAN_Master"), "Missing Decomp_TCWavKAN_Master alias"
    assert hasattr(pso_mod, "TCWavKANBlock"), "Missing TCWavKANBlock in models.pso_tcwavkan"
    assert hasattr(pso_mod, "TCWavKANBlock_Master"), "Missing TCWavKANBlock_Master alias"

    assert issubclass(pso_mod.PSOTCWavKAN, nn.Module)
    assert issubclass(pso_mod.Decomp_TCWavKAN_Master, nn.Module)
    assert pso_mod.Decomp_TCWavKAN_Master is pso_mod.PSOTCWavKAN
    assert pso_mod.TCWavKANBlock_Master is pso_mod.TCWavKANBlock

    assert hasattr(legacy_mod, "Decomp_TCWavKAN_Master"), "Missing Decomp_TCWavKAN_Master in legacy module"
    assert issubclass(legacy_mod.Decomp_TCWavKAN_Master, nn.Module)


def test_f01_03_zero_dead_legacy_or_corrupt_dumps_in_root():
    """Verify no loose binary documents or temporary dumps exist in source packages or root."""
    forbidden_exts = {".docx", ".pptx", ".tmp"}
    for pkg in ["models", "optim", "pipeline"]:
        bad_files = [
            f.name
            for f in os.scandir(pkg)
            if f.is_file() and any(f.name.lower().endswith(ext) for ext in forbidden_exts)
        ]
        assert len(bad_files) == 0, f"Found forbidden dead files in package {pkg}: {bad_files}"

    root_tmp = [
        f.name
        for f in os.scandir(".")
        if f.is_file() and f.name.lower().endswith(".tmp")
    ]
    assert len(root_tmp) == 0, f"Found temporary dump files in root: {root_tmp}"


def test_f01_04_public_api_import_integrity():
    """Verify all public package modules import with zero ImportError or circular reference errors."""
    mods = [
        "models.pso_tcwavkan",
        "models.revin",
        "models.wavelet_filter_bank",
        "models.scalable_interpatch",
        "pipeline.seeding",
        "pipeline.profiling",
        "pipeline.dataset",
    ]
    for m in mods:
        loaded = importlib.import_module(m)
        assert loaded is not None, f"Failed to import public module: {m}"
        assert m in sys.modules, f"Module {m} not registered in sys.modules"


def test_f01_05_adaptive_model_factory_conftest_contract(model_factory, test_device):
    """Verify the conftest model_factory fixture successfully instantiates an opaque-box forecasting model."""
    model = model_factory(seq_len=32, pred_len=16, c_in=7, d_model=16, K=3)
    assert model.num_parameters > 100, f"Unexpected parameter count: {model.num_parameters}"
    assert model.static_memory_mb > 0.001, f"Unexpected memory footprint: {model.static_memory_mb}"
    assert callable(model.predict), "model.predict is not callable"
    assert callable(model.forward), "model.forward is not callable"

    x = torch.randn(2, 32, 7, device=test_device)
    out = model.predict(x)
    assert out.shape == (2, 16, 1), f"Expected shape (2, 16, 1), got {out.shape}"
    assert torch.all(torch.isfinite(out)), "Model output contains NaN or Inf"


def test_f01_06_model_instantiation_with_defaults():
    """Verify direct instantiation of PSOTCWavKAN with default parameters without exceptions."""
    from models.pso_tcwavkan import PSOTCWavKAN

    model = PSOTCWavKAN()
    assert model.sl == 96, f"Expected default seq_len 96, got {model.sl}"
    assert model.pl == 96, f"Expected default pred_len 96, got {model.pl}"
    assert len(list(model.parameters())) > 0, "Model has no parameters"

    # Verify train/eval toggling
    model.train()
    assert model.training is True
    model.eval()
    assert model.training is False
