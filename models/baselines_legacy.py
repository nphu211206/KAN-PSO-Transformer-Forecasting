"""
Pure PyTorch Baseline Suite for Time-Series Forecasting.

Self-contained, zero external dependencies (strictly PyTorch and standard library).
Provides implementations of:
- RepeatLast: Persistence forecast repeating the last observed value.
- LinearForecast: Direct univariate/multivariate linear projection.
- NLinearForecast (NLinear): Normalization via last-value subtraction + linear projection.
- DLinearForecast (DLinear): Moving-average series decomposition + dual linear projection.
- PatchTST_Lite: Pure PyTorch implementation of PatchTST (RevIN + patch unfolding + Transformer encoder).
- WDKAN_Baseline: Wavelet decomposition KAN baseline for ablation comparison.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RepeatLast(nn.Module):
    """Parameter-free persistence forecast repeating the last observed value."""

    def __init__(self, pred_len: int) -> None:
        super().__init__()
        self.pred_len = int(pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dim = x.ndim
        if orig_dim == 2:
            return x[:, -1:].repeat(1, self.pred_len)
        elif orig_dim == 3:
            return x[:, -1:, :].repeat(1, self.pred_len, 1)
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {orig_dim}D")


class LinearForecast(nn.Module):
    """Direct linear autoregressive projection from lookback to horizon."""

    def __init__(self, seq_len: int, pred_len: int) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.linear = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dim = x.ndim
        if orig_dim == 2:
            return self.linear(x)
        elif orig_dim == 3:
            return self.linear(x.transpose(1, 2)).transpose(1, 2)
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {orig_dim}D")


class NLinearForecast(nn.Module):
    """Normalization via last-value subtraction, linear mapping, and addition."""

    def __init__(self, seq_len: int, pred_len: int) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.linear = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dim = x.ndim
        if orig_dim == 2:
            last = x[:, -1:].detach()
            return self.linear(x - last) + last
        elif orig_dim == 3:
            last = x[:, -1:, :].detach()
            diff = (x - last).transpose(1, 2)
            out = self.linear(diff).transpose(1, 2) + last
            return out
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {orig_dim}D")


# Alias for concise API
NLinear = NLinearForecast


class MovingAverage(nn.Module):
    """Centered moving-average series decomposition block."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("moving-average kernel_size must be a positive odd integer")
        self.kernel_size = int(kernel_size)
        self.pad = (kernel_size - 1) // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dim = x.ndim
        if orig_dim == 2:
            x_in = x.unsqueeze(-1)
        elif orig_dim == 3:
            x_in = x
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {orig_dim}D")

        # x_in: (B, L, C) -> transpose to (B, C, L)
        x_t = x_in.transpose(1, 2)
        xp = F.pad(x_t, (self.pad, self.pad), mode="replicate")
        out_t = F.avg_pool1d(xp, self.kernel_size, stride=1)
        out = out_t.transpose(1, 2)

        if orig_dim == 2:
            return out.squeeze(-1)
        return out


class DLinearForecast(nn.Module):
    """
    DLinear baseline with centered moving-average decomposition.
    Maps trend and seasonal components via independent linear projections.
    """

    def __init__(self, seq_len: int, pred_len: int, kernel_size: int = 25) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.moving_average = MovingAverage(kernel_size)
        self.seasonal = nn.Linear(self.seq_len, self.pred_len)
        self.trend = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dim = x.ndim
        if orig_dim == 2:
            trend = self.moving_average(x)
            seasonal = x - trend
            return self.seasonal(seasonal) + self.trend(trend)
        elif orig_dim == 3:
            trend = self.moving_average(x)
            seasonal = x - trend
            out_trend = self.trend(trend.transpose(1, 2)).transpose(1, 2)
            out_seas = self.seasonal(seasonal.transpose(1, 2)).transpose(1, 2)
            return out_trend + out_seas
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {orig_dim}D")


# Alias for concise API
DLinear = DLinearForecast


class PatchTST_Lite(nn.Module):
    """
    PatchTST (simplified, pure PyTorch) [Nie et al., ICLR 2023].
    Reversible instance normalization + patch unfolding + Transformer encoder + linear projection.
    Zero external dependencies.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.patch_len = int(patch_len)
        self.stride = int(stride)

        if (seq_len - patch_len) < 0:
            raise ValueError(f"seq_len ({seq_len}) must be >= patch_len ({patch_len})")

        self.n_patches = (seq_len - patch_len) // stride + 1
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(d_model * self.n_patches, pred_len)
        self.drop = nn.Dropout(dropout)

        # Instance normalization learned affine parameters
        self.affine_weight = nn.Parameter(torch.ones(1, 1, 1))
        self.affine_bias = nn.Parameter(torch.zeros(1, 1, 1))
        self.eps = 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dim = x.ndim
        if orig_dim == 2:
            x_in = x.unsqueeze(-1)
        elif orig_dim == 3:
            x_in = x
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {orig_dim}D")

        B, L, C = x_in.shape

        # Step 1: Invertible Instance Normalization
        mean = x_in.mean(dim=1, keepdim=True).detach()
        stdev = torch.sqrt(torch.var(x_in, dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        x_norm = (x_in - mean) / stdev
        x_norm = x_norm * self.affine_weight + self.affine_bias

        # Step 2: Channel-independent patching
        # Reshape to (B * C, L)
        x_flat = x_norm.transpose(1, 2).reshape(B * C, L)
        patches = x_flat.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # (B*C, n_patches, patch_len)

        # Step 3: Linear projection + positional embedding
        z = self.patch_embed(patches)  # (B*C, n_patches, d_model)
        z = z + self.pos_embed

        # Step 4: Transformer encoder
        z = self.encoder(z)

        # Step 5: Linear head projection
        out_flat = self.head(self.drop(z.flatten(start_dim=1)))  # (B*C, pred_len)
        out = out_flat.view(B, C, self.pred_len).transpose(1, 2)  # (B, pred_len, C)

        # Step 6: Safe denormalization
        safe_gamma = torch.where(
            torch.abs(self.affine_weight) < 1e-4,
            torch.sign(self.affine_weight + 1e-8) * 1e-4,
            self.affine_weight,
        )
        out_unaffine = (out - self.affine_bias) / safe_gamma
        out_phys = out_unaffine * stdev + mean

        if orig_dim == 2:
            return out_phys.squeeze(-1)
        return out_phys


class WDKAN_Baseline(nn.Module):
    """
    Wavelet Decomposition KAN baseline for empirical ablation.
    Moving average series decomposition coupled with Morlet wavelet activation.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        kernel_size: int = 25,
        wavelet_dim: int = 32,
    ) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.moving_average = MovingAverage(kernel_size)
        self.trend_proj = nn.Linear(seq_len, pred_len)
        self.seas_proj_in = nn.Linear(seq_len, wavelet_dim)
        self.seas_proj_out = nn.Linear(wavelet_dim, pred_len)
        self.omega0 = nn.Parameter(torch.tensor(5.0))
        self.scale = nn.Parameter(torch.tensor(1.0))

    def _morlet(self, z: torch.Tensor) -> torch.Tensor:
        scaled_z = z / torch.clamp(torch.abs(self.scale), min=1e-3)
        return torch.cos(self.omega0 * scaled_z) * torch.exp(-0.5 * (scaled_z**2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dim = x.ndim
        if orig_dim == 2:
            x_in = x.unsqueeze(-1)
        elif orig_dim == 3:
            x_in = x
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {orig_dim}D")

        B, L, C = x_in.shape

        mean = x_in.mean(dim=1, keepdim=True).detach()
        stdev = torch.sqrt(torch.var(x_in, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x_norm = (x_in - mean) / stdev

        trend = self.moving_average(x_norm)
        seas = x_norm - trend

        trend_t = trend.transpose(1, 2)
        seas_t = seas.transpose(1, 2)

        y_trend = self.trend_proj(trend_t)
        h_seas = self.seas_proj_in(seas_t)
        wav_seas = self._morlet(h_seas)
        y_seas = self.seas_proj_out(wav_seas)

        y_norm = (y_trend + y_seas).transpose(1, 2)
        y_phys = y_norm * stdev + mean

        if orig_dim == 2:
            return y_phys.squeeze(-1)
        return y_phys
