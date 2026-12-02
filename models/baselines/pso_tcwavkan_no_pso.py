# -*- coding: utf-8 -*-
"""
TCWavKAN (No PSO) Ablation Baseline.

Evaluates the core TCWavKAN architecture with canonical hand-tuned default hyperparameters
(without Comprehensive Learning Particle Swarm Optimization).
Directly isolates the empirical contribution of bilevel swarm optimization in NCAA Table 2 & Table 4.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from models.pso_tcwavkan import PSOTCWavKAN


class TCWavKAN_NoPSO(nn.Module):
    """
    TCWavKAN baseline with fixed default structural hyperparameters (No PSO).

    Default Hyperparameters theta_default:
    - k_1 = 25, k_2 = 49 (multi-kernel decomposition trend sizes)
    - K = 5 (wavelet octave scales)
    - p_drop = 0.05 (DropKAN probability)
    - d_model = 32
    - n_layers = 2
    - omega0 = 5.0
    - gamma_init = 0.25

    Supports:
    - M -> S: c_in=7, c_out=1 (7 load covariates -> OT)
    - S -> S: c_in=1, c_out=1
    - M -> M: c_in=7, c_out=7
    """

    def __init__(
        self,
        c_in: int = 7,
        c_out: int = 1,
        seq_len: int = 336,
        pred_len: int = 96,
        d_model: int = 32,
        n_layers: int = 2,
        K: int = 5,
        drop: float = 0.05,
        kernel_sizes: Sequence[int] = (25, 49),
        omega0: float = 5.0,
        gamma_init: float = 0.25,
        wavelet_type: str = "morlet",
        use_harmonic_bank: bool = True,
        use_router: bool = True,
        patch_size: Optional[int] = None,
        stride: Optional[int] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)

        self.model = PSOTCWavKAN(
            sl=self.seq_len,
            pl=self.pred_len,
            c_in=self.c_in,
            c_out=self.c_out,
            d_model=d_model,
            n_layers=n_layers,
            K=K,
            drop=drop,
            kernel_sizes=kernel_sizes,
            omega0=omega0,
            gamma_init=gamma_init,
            wavelet_type=wavelet_type,
            use_harmonic_bank=use_harmonic_bank,
            use_router=use_router,
            patch_size=patch_size,
            stride=stride,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dim = x.dim()
        out = self.model(x)

        if orig_dim == 2 and self.c_out == 1 and out.dim() == 3:
            return out.squeeze(-1)
        return out


# Alias for naming consistency
PSOTCWavKAN_NoPSO = TCWavKAN_NoPSO
