# -*- coding: utf-8 -*-
"""
DLinear: Are Transformers Effective for Time Series? (Zeng et al., AAAI 2023).
Centered moving-average series decomposition into trend and seasonal components,
mapped by independent linear layers.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MovingAverage(nn.Module):
    """Centered moving-average series decomposition block."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("moving-average kernel_size must be a positive odd integer")
        self.kernel_size = int(kernel_size)
        self.pad = (kernel_size - 1) // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, C, L)
        xp = F.pad(x, (self.pad, self.pad), mode="replicate")
        return F.avg_pool1d(xp, self.kernel_size, stride=1)


class DLinear(nn.Module):
    """
    DLinear time-series forecasting model.

    Supports:
    - M -> S: c_in=7, c_out=1 (extracts target channel OT at index -1)
    - S -> S: c_in=1, c_out=1
    - M -> M: c_in=7, c_out=7
    """

    def __init__(
        self,
        c_in: Optional[int] = None,
        c_out: Optional[int] = None,
        seq_len: int = 336,
        pred_len: int = 96,
        kernel_size: int = 25,
        individual: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.c_in = int(c_in) if c_in is not None else None
        self.c_out = int(c_out) if c_out is not None else None
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.individual = individual

        self.decomposition = MovingAverage(kernel_size)

        if self.individual and self.c_in is not None:
            self.linear_trend = nn.ModuleList([
                nn.Linear(self.seq_len, self.pred_len) for _ in range(self.c_in)
            ])
            self.linear_seas = nn.ModuleList([
                nn.Linear(self.seq_len, self.pred_len) for _ in range(self.c_in)
            ])
        else:
            self.individual = False
            self.linear_trend = nn.Linear(self.seq_len, self.pred_len)
            self.linear_seas = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, seq_len, c_in) or (B, seq_len).

        Returns
        -------
        torch.Tensor
            Forecast tensor of shape (B, pred_len, c_out) or (B, pred_len).
        """
        orig_dim = x.dim()
        if orig_dim == 2:
            x_in = x.unsqueeze(-1)  # (B, L, 1)
        elif orig_dim == 3:
            x_in = x
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {orig_dim}D")

        B, L, C = x_in.shape
        # Permute to (B, C, L) for 1D convolution
        x_perm = x_in.permute(0, 2, 1)

        trend = self.decomposition(x_perm)  # (B, C, L)
        seasonal = x_perm - trend          # (B, C, L)

        if self.individual:
            trend_out = torch.zeros(B, C, self.pred_len, device=x.device, dtype=x.dtype)
            seas_out = torch.zeros(B, C, self.pred_len, device=x.device, dtype=x.dtype)
            for i in range(C):
                idx = min(i, self.c_in - 1)
                trend_out[:, i, :] = self.linear_trend[idx](trend[:, i, :])
                seas_out[:, i, :] = self.linear_seas[idx](seasonal[:, i, :])
        else:
            trend_out = self.linear_trend(trend)     # (B, C, H)
            seas_out = self.linear_seas(seasonal)    # (B, C, H)

        y_all = (trend_out + seas_out).permute(0, 2, 1)  # (B, H, C)

        # Handle M -> S slicing (OT at index -1) or general c_out
        if self.c_out is not None:
            if self.c_out == 1 and C > 1:
                out = y_all[:, :, -1:]
            elif self.c_out <= C:
                out = y_all[:, :, :self.c_out]
            else:
                out = y_all
        else:
            out = y_all

        if orig_dim == 2 and self.c_out == 1:
            return out.squeeze(-1)
        return out


# Backward compatibility alias
DLinearForecast = DLinear
