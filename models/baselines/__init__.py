# -*- coding: utf-8 -*-
"""
models/baselines/ — Pure PyTorch Baseline Suite for Power Transformer Thermal Dynamics.

All models conform to the standard interface:
- __init__(c_in: int = 7, c_out: int = 1, seq_len: int = 336, pred_len: int = 96, **kwargs)
- forward(x: torch.Tensor) -> torch.Tensor of shape (B, pred_len, c_out)
- Full support for both M -> S (c_in=7, c_out=1) and S -> S (c_in=1, c_out=1)
"""

from __future__ import annotations

# Legacy backward-compatibility baseline imports
from models.baselines_legacy import (
    RepeatLast,
    LinearForecast,
    PatchTST_Lite,
    WDKAN_Baseline,
)

# Canonical 2023-2026 baselines
from models.baselines.dlinear import DLinear, DLinearForecast
from models.baselines.nlinear import NLinear, NLinearForecast
from models.baselines.itransformer import iTransformer, ITransformer
from models.baselines.moderntcn import ModernTCN
from models.baselines.fedformer import FEDformer
from models.baselines.patchtst import PatchTST
from models.baselines.timekan import BSplineKAN_TS, TimeKAN
from models.baselines.thermal_ode import ThermalODE, IEEE_C57_91_ThermalODE
from models.baselines.pso_tcwavkan_no_pso import TCWavKAN_NoPSO, PSOTCWavKAN_NoPSO
from models.baselines.pso_tcwavkan_random_search import (
    TCWavKAN_RandomSearch,
    PSOTCWavKAN_RandomSearch,
)

__all__ = [
    # Legacy backward-compatibility
    "RepeatLast",
    "LinearForecast",
    "PatchTST_Lite",
    "WDKAN_Baseline",
    # Modern canonical baselines
    "DLinear",
    "DLinearForecast",
    "NLinear",
    "NLinearForecast",
    "iTransformer",
    "ITransformer",
    "ModernTCN",
    "FEDformer",
    "PatchTST",
    "BSplineKAN_TS",
    "TimeKAN",
    "ThermalODE",
    "IEEE_C57_91_ThermalODE",
    # Ablation baselines
    "TCWavKAN_NoPSO",
    "PSOTCWavKAN_NoPSO",
    "TCWavKAN_RandomSearch",
    "PSOTCWavKAN_RandomSearch",
]
