# -*- coding: utf-8 -*-
"""
IEEE Std C57.91-2011 Exponential Top-Oil Thermal Model / ODE Baseline.
Implements the canonical physical transformer thermal ODE (Clause 7, Annex G; IEC 60076-7)
as a differentiable, parameter-bounded PyTorch module.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ThermalODE(nn.Module):
    """
    IEEE Std C57.91-2011 Clause 7 Top-Oil Differential Thermal Model.

    Physical ODE Formulation:
      tau_TO * d(Delta Theta_TO)/dt + Delta Theta_TO = Delta Theta_TO,U
      Delta Theta_TO,U(t) = Delta Theta_TO,R * [ (K(t)^2 * R + 1) / (R + 1) ]^n

    Discrete Recursive Exponential Step:
      Delta Theta_TO[t] = Delta Theta_TO,U[t] + (Delta Theta_TO[t-1] - Delta Theta_TO,U[t]) * exp(-Delta t / tau_TO)
      Theta_TO[t] = Theta_amb[t] + Delta Theta_TO[t]

    Supports:
    - M -> S: c_in=7, c_out=1 (extracts load covariates, projects load trajectory, integrates ODE)
    - S -> S: c_in=1, c_out=1 (exponential relaxation from observed OT)
    - M -> M: c_in=7, c_out=7
    """

    def __init__(
        self,
        c_in: int = 7,
        c_out: int = 1,
        seq_len: int = 336,
        pred_len: int = 96,
        dt: float = 1.0,
        tau_to_init: float = 3.0,
        delta_theta_rated_init: float = 55.0,
        R_init: float = 5.0,
        n_init: float = 0.8,
        **kwargs,
    ) -> None:
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.dt = float(dt)

        # Differentiable unconstrained parameters mapped via sigmoid to physical bounds:
        # tau_to in [1.0, 5.0] hours
        # delta_theta_rated in [35.0, 65.0] deg C
        # R in [2.5, 6.0]
        # n in [0.7, 1.0]
        self.raw_tau = nn.Parameter(torch.tensor(self._inv_sigmoid((tau_to_init - 1.0) / 4.0)))
        self.raw_delta_theta = nn.Parameter(torch.tensor(self._inv_sigmoid((delta_theta_rated_init - 35.0) / 30.0)))
        self.raw_R = nn.Parameter(torch.tensor(self._inv_sigmoid((R_init - 2.5) / 3.5)))
        self.raw_n = nn.Parameter(torch.tensor(self._inv_sigmoid((n_init - 0.7) / 0.3)))

        # Load projector: predicts future load factor trajectory from historical covariates
        self.load_projector = nn.Linear(self.seq_len, self.pred_len)

        # Ambient baseline projection: linear autoregressive ambient / diurnal estimator
        self.ambient_projector = nn.Linear(self.seq_len, self.pred_len)

    @staticmethod
    def _inv_sigmoid(val: float) -> float:
        val = min(max(val, 1e-4), 1.0 - 1e-4)
        return math.log(val / (1.0 - val))

    @property
    def tau_to(self) -> torch.Tensor:
        return 1.0 + 4.0 * torch.sigmoid(self.raw_tau)

    @property
    def delta_theta_rated(self) -> torch.Tensor:
        return 35.0 + 30.0 * torch.sigmoid(self.raw_delta_theta)

    @property
    def R(self) -> torch.Tensor:
        return 2.5 + 3.5 * torch.sigmoid(self.raw_R)

    @property
    def n(self) -> torch.Tensor:
        return 0.7 + 0.3 * torch.sigmoid(self.raw_n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dim = x.dim()
        if orig_dim == 2:
            x_in = x.unsqueeze(-1)  # (B, L, 1)
        elif orig_dim == 3:
            x_in = x
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {orig_dim}D")

        B, L, C = x_in.shape

        # Retrieve physically bounded parameters
        tau = self.tau_to
        d_theta_r = self.delta_theta_rated
        r_loss = self.R
        exp_n = self.n

        alpha = torch.exp(-self.dt / tau)

        # In M -> S: target OT is at index -1, load covariates are at indices 0..-2
        if C > 1:
            # Estimate current electrical load proxy from load channels
            # Average normalized absolute electrical load
            load_proxy = torch.mean(torch.abs(x_in[:, :, :-1]), dim=-1)  # (B, L)
            # Historical top-oil temperature
            ot_hist = x_in[:, :, -1]  # (B, L)
        else:
            load_proxy = torch.abs(x_in[:, :, 0])  # (B, L)
            ot_hist = x_in[:, :, 0]  # (B, L)

        # Project load trajectory into future horizon: (B, H)
        future_load = F.relu(self.load_projector(load_proxy))

        # Project estimated baseline ambient: (B, H)
        future_ambient = self.ambient_projector(ot_hist)

        # Initial top-oil temperature at t = 0
        ot_current = ot_hist[:, -1]  # (B,)

        # Ultimate top-oil rise per future time step:
        # Delta Theta_TO,U[t] = Delta Theta_TO,R * ((K[t]^2 * R + 1) / (R + 1))^n
        load_sq = future_load ** 2
        theta_u = d_theta_r * ((load_sq * r_loss + 1.0) / (r_loss + 1.0)) ** exp_n  # (B, H)

        # Roll exponential ODE forward sequentially across horizon H
        predictions = []
        ot_prev = ot_current

        for t in range(self.pred_len):
            u_t = theta_u[:, t] + future_ambient[:, t]
            ot_next = ot_prev * alpha + u_t * (1.0 - alpha)
            predictions.append(ot_next)
            ot_prev = ot_next

        # Stack predictions along time: (B, H) -> (B, H, 1)
        y_target = torch.stack(predictions, dim=-1).unsqueeze(-1)

        if self.c_out == 1:
            out = y_target
        else:
            # Replicate or tile to c_out if M -> M
            out = y_target.repeat(1, 1, self.c_out)

        if orig_dim == 2 and self.c_out == 1:
            return out.squeeze(-1)
        return out


# Alias matching IEEE standard name
IEEE_C57_91_ThermalODE = ThermalODE