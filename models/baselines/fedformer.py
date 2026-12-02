# -*- coding: utf-8 -*-
"""
FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting
(Zhou et al., ICML 2022).
Pure PyTorch implementation combining series decomposition, Fourier frequency mode selection,
complex weight frequency self-attention, and trend projection.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MovingAverageDecomp(nn.Module):
    """Centered moving-average series decomposition block."""

    def __init__(self, kernel_size: int = 25) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        if self.kernel_size % 2 == 0:
            self.kernel_size += 1
        self.pad = (self.kernel_size - 1) // 2

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x shape: (B, L, C)
        x_perm = x.permute(0, 2, 1)  # (B, C, L)
        xp = F.pad(x_perm, (self.pad, self.pad), mode="replicate")
        trend = F.avg_pool1d(xp, self.kernel_size, stride=1).permute(0, 2, 1)  # (B, L, C)
        seasonal = x - trend
        return seasonal, trend


class FourierBlock(nn.Module):
    """
    Fourier frequency domain representation and mode selection block.
    Computes rfft along time, selects top frequency modes, and applies complex weight tensor multiplication.
    """

    def __init__(self, in_channels: int, out_channels: int, modes: int = 32) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        # Complex weights for selected frequency modes: (in_channels, out_channels, modes)
        # Stored as real and imaginary parameter tensors
        scale = 1.0 / (in_channels * out_channels)
        self.weights_real = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))
        self.weights_imag = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))

    def compl_mul1d(
        self,
        order: str,
        x: torch.Tensor,
        w_real: torch.Tensor,
        w_imag: torch.Tensor,
    ) -> torch.Tensor:
        # x: (B, in_channels, modes) complex
        # w: (in_channels, out_channels, modes)
        x_real = x.real
        x_imag = x.imag

        out_real = torch.einsum("bim,iom->bom", x_real, w_real) - torch.einsum("bim,iom->bom", x_imag, w_imag)
        out_imag = torch.einsum("bim,iom->bom", x_real, w_imag) + torch.einsum("bim,iom->bom", x_imag, w_real)
        return torch.complex(out_real, out_imag)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, L, C)
        B, L, C = x.shape
        orig_dtype = x.dtype
        x_perm = x.permute(0, 2, 1).float()  # (B, C, L) in float32 for cuFFT stability

        # Compute Real FFT along temporal dimension in float32
        x_fft = torch.fft.rfft(x_perm, dim=-1)  # (B, C, L//2 + 1)
        total_modes = x_fft.shape[-1]
        actual_modes = min(self.modes, total_modes)

        # Extract lowest frequency modes
        x_modes = x_fft[:, :, :actual_modes]  # (B, C, actual_modes)
        w_r = self.weights_real[:, :, :actual_modes].float()
        w_i = self.weights_imag[:, :, :actual_modes].float()

        out_fft_modes = self.compl_mul1d("bim,iom->bom", x_modes, w_r, w_i)

        # Pad remaining frequency modes with zero
        out_fft = torch.zeros(B, self.out_channels, total_modes, device=x.device, dtype=torch.complex64)
        out_fft[:, :, :actual_modes] = out_fft_modes

        # Inverse Real FFT
        out = torch.fft.irfft(out_fft, n=L, dim=-1)  # (B, C_out, L)
        return out.permute(0, 2, 1).to(dtype=orig_dtype)  # (B, L, C_out)


class FEDformer(nn.Module):
    """
    FEDformer architecture for long-term multivariate and univariate time-series forecasting.

    Supports:
    - M -> S: c_in=7, c_out=1 (extracts target channel OT at index -1)
    - S -> S: c_in=1, c_out=1
    - M -> M: c_in=7, c_out=7
    """

    def __init__(
        self,
        c_in: int = 7,
        c_out: int = 1,
        seq_len: int = 336,
        pred_len: int = 96,
        modes: int = 32,
        d_model: int = 64,
        kernel_size: int = 25,
        dropout: float = 0.05,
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

        # Series decomposition
        self.decomposition = MovingAverageDecomp(kernel_size=kernel_size)

        # Value embeddings
        self.enc_embedding = nn.Linear(self.c_in, self.d_model)

        # Frequency Enhanced Block
        actual_modes = min(modes, self.seq_len // 2)
        actual_modes = max(2, actual_modes)
        self.fourier_block1 = FourierBlock(self.d_model, self.d_model, modes=actual_modes)
        self.norm1 = nn.LayerNorm(self.d_model)

        self.fourier_block2 = FourierBlock(self.d_model, self.d_model, modes=actual_modes)
        self.norm2 = nn.LayerNorm(self.d_model)

        # Seasonal projection from lookback to horizon
        self.seasonal_conv = nn.Conv1d(
            in_channels=self.seq_len,
            out_channels=self.pred_len,
            kernel_size=1,
            bias=True,
        )
        self.seasonal_linear = nn.Linear(self.d_model, self.c_in)

        # Trend linear projection
        self.trend_projection = nn.Linear(self.seq_len, self.pred_len)

        self.dropout = nn.Dropout(dropout)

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

        # Step 2: Series Decomposition
        seasonal_init, trend_init = self.decomposition(x_norm)  # (B, L, C)

        # Step 3: Trend Projection
        # (B, L, C) -> (B, C, L) -> linear -> (B, C, H) -> (B, H, C)
        trend_out = self.trend_projection(trend_init.permute(0, 2, 1)).permute(0, 2, 1)

        # Step 4: Seasonal Fourier Enhanced Processing
        seas_emb = self.enc_embedding(seasonal_init)  # (B, L, D)

        h = self.fourier_block1(seas_emb)
        h = self.norm1(seas_emb + self.dropout(h))

        h2 = self.fourier_block2(h)
        h = self.norm2(h + self.dropout(h2))

        # Project temporal dimension from L to H
        seas_proj = self.seasonal_conv(h)  # (B, H, D)
        seas_out = self.seasonal_linear(seas_proj)  # (B, H, C)

        # Step 5: Recompose
        y_all = trend_out + seas_out  # (B, H, C)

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
