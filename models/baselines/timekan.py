# -*- coding: utf-8 -*-
"""
TimeKAN & B-Spline KAN Baselines for Time-Series Forecasting.

Provides:
1. BSplineKAN_TS: Canonical B-Spline Kolmogorov-Arnold Network for time-series forecasting.
   Implements Cox-de Boor recursive polynomial spline bases over a bounded knot grid [-1, 1].
   Demonstrates spline boundary saturation where partial B_i / partial x = 0 for |x| > 1,
   collapsing the adaptive spline to a static linear/SiLU MLP.
2. TimeKAN: Multi-scale frequency decomposition combined with KAN non-linear mixing.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class BSplineLinear(nn.Module):
    """
    B-Spline Kolmogorov-Arnold linear layer implementing Cox-de Boor basis expansion.
    f(x) = b(x) * w_base + sum_i c_i * B_i(x)
    where b(x) = silu(x) and B_i(x) are piecewise cubic B-splines.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-1.0, 1.0),
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        # Base residual linear mapping: w_base * silu(x)
        self.base_linear = nn.Linear(in_features, out_features)

        # Uniform knot vector extended by spline_order on both sides
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.linspace(
            grid_range[0] - spline_order * h,
            grid_range[1] + spline_order * h,
            grid_size + 2 * spline_order + 1,
        )
        self.register_buffer("grid", grid)

        # Spline coefficient tensor: (out_features, in_features, grid_size + spline_order)
        num_splines = grid_size + spline_order
        self.spline_weight = nn.Parameter(
            torch.randn(out_features, in_features, num_splines) * (1.0 / math.sqrt(in_features * num_splines))
        )

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluates Cox-de Boor B-spline basis functions for input x of shape (..., in_features).
        Returns tensor of shape (..., in_features, num_splines).
        """
        # x shape: (..., in_features, 1)
        x_expanded = x.unsqueeze(-1)
        grid = self.grid

        # Order 0 basis
        bases = ((x_expanded >= grid[:-1]) & (x_expanded < grid[1:])).float()

        # Cox-de Boor recursion up to spline_order
        for k in range(1, self.spline_order + 1):
            denom1 = grid[k:-1] - grid[: -k - 1]
            denom2 = grid[k + 1 :] - grid[1:-k]

            term1 = (x_expanded - grid[: -k - 1]) / (denom1 + 1e-8) * bases[..., :-1]
            term2 = (grid[k + 1 :] - x_expanded) / (denom2 + 1e-8) * bases[..., 1:]
            bases = term1 + term2

        return bases

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base residual pathway
        base_out = self.base_linear(F.silu(x))

        # Spline expansion pathway
        # x: (..., in_features) -> bases: (..., in_features, num_splines)
        bases = self.b_splines(x)
        # Einsum: sum over in_features and num_splines
        spline_out = torch.einsum("...in,oin->...o", bases, self.spline_weight)

        return base_out + spline_out


class BSplineKAN_TS(nn.Module):
    """
    B-Spline KAN time-series forecasting model.
    Applies reversible instance normalization, multi-kernel trend decomposition,
    and B-spline KAN non-linear layers.
    """

    def __init__(
        self,
        c_in: int = 7,
        c_out: int = 1,
        seq_len: int = 336,
        pred_len: int = 96,
        d_model: int = 64,
        grid_size: int = 5,
        spline_order: int = 3,
        use_norm: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.d_model = int(d_model)
        self.use_norm = use_norm
        self.eps = 1e-5

        # Trend linear projection
        self.trend_projection = nn.Linear(self.seq_len, self.pred_len)

        # Spline KAN layers for seasonal processing
        self.kan1 = BSplineLinear(self.seq_len, self.d_model, grid_size=grid_size, spline_order=spline_order)
        self.kan2 = BSplineLinear(self.d_model, self.pred_len, grid_size=grid_size, spline_order=spline_order)

        # Cross-channel linear projection if multivariate
        if self.c_in > 1:
            self.channel_proj = nn.Linear(self.c_in, self.c_out)
        else:
            self.channel_proj = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dim = x.dim()
        if orig_dim == 2:
            x_in = x.unsqueeze(-1)  # (B, L, 1)
        elif orig_dim == 3:
            x_in = x
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {orig_dim}D")

        B, L, C = x_in.shape

        # Step 1: Normalization
        if self.use_norm:
            mean = x_in.mean(dim=1, keepdim=True).detach()
            stdev = torch.sqrt(torch.var(x_in, dim=1, keepdim=True, unbiased=False) + self.eps).detach()
            x_norm = (x_in - mean) / stdev
        else:
            x_norm = x_in
            mean = torch.zeros(B, 1, C, device=x.device, dtype=x.dtype)
            stdev = torch.ones(B, 1, C, device=x.device, dtype=x.dtype)

        # Step 2: Permute to (B, C, L)
        x_perm = x_norm.permute(0, 2, 1)

        # Step 3: Trend & Seasonal Pathways
        trend_out = self.trend_projection(x_perm)  # (B, C, H)

        # Spline KAN seasonal processing
        h_kan = self.kan1(x_perm)                 # (B, C, D)
        seas_out = self.kan2(h_kan)               # (B, C, H)

        y_all = (trend_out + seas_out).permute(0, 2, 1)  # (B, H, C)

        # Step 4: Target Selection and Denormalization
        if self.channel_proj is not None:
            y_target = self.channel_proj(y_all)
        else:
            y_target = y_all

        if self.c_out == 1 and C > 1:
            mean_target = mean[:, :, -1:]
            stdev_target = stdev[:, :, -1:]
        elif self.c_out <= C:
            mean_target = mean[:, :, :self.c_out]
            stdev_target = stdev[:, :, :self.c_out]
        else:
            mean_target = mean
            stdev_target = stdev

        y_out = y_target * stdev_target + mean_target

        if orig_dim == 2 and self.c_out == 1:
            return y_out.squeeze(-1)
        return y_out


class TimeKAN(nn.Module):
    """
    TimeKAN architecture: Multi-scale frequency decomposition combined with KAN layers.
    Decomposes series into high, mid, and low frequency bands using multi-scale pooling,
    mapping frequency bands via KAN layers for non-linear frequency and cross-variate mixing.
    """

    def __init__(
        self,
        c_in: int = 7,
        c_out: int = 1,
        seq_len: int = 336,
        pred_len: int = 96,
        d_model: int = 64,
        grid_size: int = 5,
        use_norm: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.d_model = int(d_model)
        self.use_norm = use_norm
        self.eps = 1e-5

        # Multi-scale pooling for frequency separation
        self.pool_low = nn.AvgPool1d(kernel_size=15, stride=1, padding=7)
        self.pool_mid = nn.AvgPool1d(kernel_size=7, stride=1, padding=3)

        # B-spline KAN projection layers for each frequency band
        self.kan_low = BSplineLinear(self.seq_len, self.pred_len, grid_size=grid_size)
        self.kan_mid = BSplineLinear(self.seq_len, self.pred_len, grid_size=grid_size)
        self.kan_high = BSplineLinear(self.seq_len, self.pred_len, grid_size=grid_size)

        # Frequency fusion layer
        self.fusion = nn.Linear(self.pred_len * 3, self.pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dim = x.dim()
        if orig_dim == 2:
            x_in = x.unsqueeze(-1)  # (B, L, 1)
        elif orig_dim == 3:
            x_in = x
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {orig_dim}D")

        B, L, C = x_in.shape

        # Step 1: Normalization
        if self.use_norm:
            mean = x_in.mean(dim=1, keepdim=True).detach()
            stdev = torch.sqrt(torch.var(x_in, dim=1, keepdim=True, unbiased=False) + self.eps).detach()
            x_norm = (x_in - mean) / stdev
        else:
            x_norm = x_in
            mean = torch.zeros(B, 1, C, device=x.device, dtype=x.dtype)
            stdev = torch.ones(B, 1, C, device=x.device, dtype=x.dtype)

        # Step 2: Permute to (B, C, L)
        x_perm = x_norm.permute(0, 2, 1)

        # Step 3: Frequency Band Decomposition
        low_band = self.pool_low(x_perm)
        mid_band = self.pool_mid(x_perm) - low_band
        high_band = x_perm - self.pool_mid(x_perm)

        # Step 4: KAN Processing per Band
        out_low = self.kan_low(low_band)     # (B, C, H)
        out_mid = self.kan_mid(mid_band)     # (B, C, H)
        out_high = self.kan_high(high_band)  # (B, C, H)

        # Step 5: Multi-Band Concatenation and Fusion
        concat_bands = torch.cat([out_low, out_mid, out_high], dim=-1)  # (B, C, 3*H)
        y_all = self.fusion(concat_bands).permute(0, 2, 1)              # (B, H, C)

        # Step 6: Target Selection and Denormalization
        if self.c_out == 1 and C > 1:
            y_target = y_all[:, :, -1:]
            mean_target = mean[:, :, -1:]
            stdev_target = stdev[:, :, -1:]
        elif self.c_out <= C:
            y_target = y_all[:, :, :self.c_out]
            mean_target = mean[:, :, :self.c_out]
            stdev_target = stdev[:, :, :self.c_out]
        else:
            y_target = y_all
            mean_target = mean
            stdev_target = stdev

        out = y_target * stdev_target + mean_target

        if orig_dim == 2 and self.c_out == 1:
            return out.squeeze(-1)
        return out
