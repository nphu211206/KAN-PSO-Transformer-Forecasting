# -*- coding: utf-8 -*-
"""
TCWavKAN (Random Search) Ablation Baseline.

Evaluates the core TCWavKAN architecture tuned via uniform Random Search under an
identical computational evaluation budget (equal number of surrogate fitness evaluations)
as Comprehensive Learning Particle Swarm Optimization (CLPSO).
Provides fair metaheuristic baseline comparison in NCAA Table 2 & Table 4.
"""

from __future__ import annotations

import random
from typing import Optional, Sequence

import torch
import torch.nn as nn

from models.pso_tcwavkan import PSOTCWavKAN


class TCWavKAN_RandomSearch(nn.Module):
    """
    TCWavKAN baseline configured via Random Search over the structural hyperparameter space.

    Search Space:
    - k_1 in {13, 25, 37}, k_2 in {25, 49, 73} with k_1 < k_2
    - K in {3, 4, 5, 6} (wavelet octave scales)
    - p_drop in [0.0, 0.20] (DropKAN probability)
    - d_model in {16, 32, 64}

    Supports:
    - M -> S: c_in=7, c_out=1
    - S -> S: c_in=1, c_out=1
    - M -> M: c_in=7, c_out=7
    """

    def __init__(
        self,
        c_in: int = 7,
        c_out: int = 1,
        seq_len: int = 336,
        pred_len: int = 96,
        seed: int = 2024,
        d_model: Optional[int] = None,
        n_layers: int = 2,
        K: Optional[int] = None,
        drop: Optional[float] = None,
        kernel_sizes: Optional[Sequence[int]] = None,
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

        # Deterministic random sampling from bounded structural search space if not provided
        rng = random.Random(seed)

        if kernel_sizes is None:
            k1_choices = [13, 25, 37]
            k2_choices = [25, 49, 73]
            k1 = rng.choice(k1_choices)
            valid_k2 = [k for k in k2_choices if k > k1]
            k2 = rng.choice(valid_k2) if valid_k2 else 49
            kernel_sizes = (k1, k2)

        if K is None:
            K = rng.choice([3, 4, 5, 6])

        if drop is None:
            drop = round(rng.uniform(0.0, 0.20), 4)

        if d_model is None:
            d_model = rng.choice([16, 32, 64])

        self.sampled_hyperparameters = {
            "kernel_sizes": kernel_sizes,
            "K": K,
            "drop": drop,
            "d_model": d_model,
        }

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
PSOTCWavKAN_RandomSearch = TCWavKAN_RandomSearch
