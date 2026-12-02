# -*- coding: utf-8 -*-
"""
Models package for PSO-TCWavKAN Architecture and Baseline Suite.
"""

from models.revin import RevIN
from models.wavelet_filter_bank import MultiWaveletFilterBank, WaveletPositionalMixing
from models.scalable_interpatch import ScalableInterPatchMixing
from models.pso_tcwavkan import (
    PSOTCWavKAN,
    Decomp_TCWavKAN_Master,
    TCWavKANBlock,
    TCWavKANBlock_Master,
    InstanceAdaptiveRouter,
    DropKAN,
    MultiKernelSeriesDecomposition,
    AdaptiveDualFFTHead,
    CrossChannelPatchMixer,
)
from models.physics_loss import (
    IEEE_C57_91_Constants,
    compute_load_ratio,
    calculate_hotspot_temperature,
    calculate_relative_aging_rate,
    calculate_montsinger_aging_rate,
    ThermalInertiaLoss,
    evaluate_dtr_metrics,
)
from models.baselines import (
    RepeatLast,
    LinearForecast,
    NLinearForecast,
    NLinear,
    DLinearForecast,
    DLinear,
    PatchTST_Lite,
    WDKAN_Baseline,
)

__all__ = [
    "RevIN",
    "MultiWaveletFilterBank",
    "WaveletPositionalMixing",
    "ScalableInterPatchMixing",
    "PSOTCWavKAN",
    "Decomp_TCWavKAN_Master",
    "TCWavKANBlock",
    "TCWavKANBlock_Master",
    "InstanceAdaptiveRouter",
    "DropKAN",
    "MultiKernelSeriesDecomposition",
    "AdaptiveDualFFTHead",
    "CrossChannelPatchMixer",
    "IEEE_C57_91_Constants",
    "compute_load_ratio",
    "calculate_hotspot_temperature",
    "calculate_relative_aging_rate",
    "calculate_montsinger_aging_rate",
    "ThermalInertiaLoss",
    "evaluate_dtr_metrics",
    "RepeatLast",
    "LinearForecast",
    "NLinearForecast",
    "NLinear",
    "DLinearForecast",
    "DLinear",
    "PatchTST_Lite",
    "WDKAN_Baseline",
]
