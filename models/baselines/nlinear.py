# -*- coding: utf-8 -*-
"""
NLinear: Are Transformers Effective for Time Series? (Zeng et al., AAAI 2023).
Normalization via last-value subtraction, linear mapping, and last-value addition.
Provides invariance to distribution shift and trend drift.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class NLinear(nn.Module):
    """
    NLinear time-series forecasting model.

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
        individual: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.c_in = int(c_in) if c_in is not None else None
        self.c_out = int(c_out) if c_out is not None else None
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.individual = individual

        if self.individual and self.c_in is not None:
            self.linear = nn.ModuleList([
                nn.Linear(self.seq_len, self.pred_len) for _ in range(self.c_in)
            ])
        else:
            self.individual = False
            self.linear = nn.Linear(self.seq_len, self.pred_len)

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
        last_val = x_in[:, -1:, :].detach()  # (B, 1, C)
        x_sub = x_in - last_val              # (B, L, C)

        x_perm = x_sub.permute(0, 2, 1)      # (B, C, L)

        if self.individual:
            out_perm = torch.zeros(B, C, self.pred_len, device=x.device, dtype=x.dtype)
            for i in range(C):
                idx = min(i, self.c_in - 1)
                out_perm[:, i, :] = self.linear[idx](x_perm[:, i, :])
        else:
            out_perm = self.linear(x_perm)   # (B, C, H)

        y_all = out_perm.permute(0, 2, 1) + last_val  # (B, H, C)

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
NLinearForecast = NLinear
