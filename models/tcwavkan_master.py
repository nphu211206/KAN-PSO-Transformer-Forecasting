# -*- coding: utf-8 -*-
"""
Backward-compatibility shim for models.tcwavkan_master.
Canonical implementation has been modularized and relocated to models.pso_tcwavkan.
"""

from models.pso_tcwavkan import (
    PSOTCWavKAN,
    Decomp_TCWavKAN_Master,
    TCWavKANBlock,
    TCWavKANBlock_Master,
    MultiKernelSeriesDecomposition,
    DropKAN,
    AdaptiveDualFFTHead,
    InstanceAdaptiveRouter,
)

__all__ = [
    "PSOTCWavKAN",
    "Decomp_TCWavKAN_Master",
    "TCWavKANBlock",
    "TCWavKANBlock_Master",
    "MultiKernelSeriesDecomposition",
    "DropKAN",
    "AdaptiveDualFFTHead",
    "InstanceAdaptiveRouter",
]
