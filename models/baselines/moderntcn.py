# -*- coding: utf-8 -*-
"""
ModernTCN: Modern Convolutional Network for Long-term Time Series Forecasting (Luo et al., ICLR 2024).
Pure PyTorch implementation combining patch stem, depthwise large-kernel convolutions,
and two-stage ConvFFNs (intra-variable and inter-variable cross-channel mixing).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModernTCNBlock(nn.Module):
    """
    ModernTCN core block featuring:
    1. Depthwise large-kernel 1D convolution along temporal patches.
    2. ConvFFN1: Intra-variable mixing across feature maps (groups=c_in).
    3. ConvFFN2: Inter-variable mixing across variates (groups=d_model).
    """

    def __init__(
        self,
        c_in: int,
        d_model: int,
        kernel_size: int = 31,
        ffn_ratio: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.c_in = c_in
        self.d_model = d_model
        pad = (kernel_size - 1) // 2

        # 1. Depthwise large-kernel convolution along the patch dimension
        self.dw_conv = nn.Conv1d(
            in_channels=c_in * d_model,
            out_channels=c_in * d_model,
            kernel_size=kernel_size,
            padding=pad,
            groups=c_in * d_model,
        )
        self.norm1 = nn.BatchNorm1d(c_in * d_model)

        # 2. ConvFFN1: Intra-variable mixing (groups = c_in)
        d_ffn = d_model * ffn_ratio
        self.ffn1_conv1 = nn.Conv1d(c_in * d_model, c_in * d_ffn, kernel_size=1, groups=c_in)
        self.ffn1_act = nn.GELU()
        self.ffn1_conv2 = nn.Conv1d(c_in * d_ffn, c_in * d_model, kernel_size=1, groups=c_in)
        self.norm2 = nn.BatchNorm1d(c_in * d_model)

        # 3. ConvFFN2: Inter-variable cross-channel mixing (groups = d_model)
        c_ffn = c_in * ffn_ratio
        self.ffn2_conv1 = nn.Conv1d(d_model * c_in, d_model * c_ffn, kernel_size=1, groups=d_model)
        self.ffn2_act = nn.GELU()
        self.ffn2_conv2 = nn.Conv1d(d_model * c_ffn, d_model * c_in, kernel_size=1, groups=d_model)
        self.norm3 = nn.BatchNorm1d(c_in * d_model)

        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, C, D, N) where C = c_in, D = d_model, N = num_patches
        B, C, D, N = x.shape

        # Step 1: Depthwise Large-Kernel Conv
        # Reshape to (B, C*D, N)
        h = x.reshape(B, C * D, N)
        res1 = h
        h = self.dw_conv(h)
        h = self.norm1(h)
        h = self.drop(h) + res1

        # Step 2: ConvFFN1 (Intra-variable temporal mixing)
        res2 = h
        h_ffn1 = self.ffn1_conv1(h)
        h_ffn1 = self.ffn1_act(h_ffn1)
        h_ffn1 = self.drop(h_ffn1)
        h_ffn1 = self.ffn1_conv2(h_ffn1)
        h = self.norm2(h_ffn1) + res2

        # Step 3: ConvFFN2 (Inter-variable cross-channel mixing)
        # Reshape to (B, D, C, N) then (B, D*C, N)
        h_perm = h.reshape(B, C, D, N).permute(0, 2, 1, 3).reshape(B, D * C, N)
        res3 = h_perm
        h_ffn2 = self.ffn2_conv1(h_perm)
        h_ffn2 = self.ffn2_act(h_ffn2)
        h_ffn2 = self.drop(h_ffn2)
        h_ffn2 = self.ffn2_conv2(h_ffn2)
        h_perm = self.norm3(h_ffn2.reshape(B, D, C, N).permute(0, 2, 1, 3).reshape(B, C * D, N))
        h = h_perm + res2

        # Return to (B, C, D, N)
        return h.reshape(B, C, D, N)


class ModernTCN(nn.Module):
    """
    ModernTCN forecasting model for multivariate and univariate time series.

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
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 64,
        kernel_size: int = 15,
        n_layers: int = 2,
        ffn_ratio: int = 2,
        dropout: float = 0.05,
        use_norm: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.d_model = int(d_model)
        self.use_norm = use_norm
        self.eps = 1e-5

        # Compute number of patches with temporal padding
        self.pad_len = 0
        if self.seq_len < self.patch_len:
            self.pad_len = self.patch_len - self.seq_len
        else:
            remainder = (self.seq_len - self.patch_len) % self.stride
            if remainder != 0:
                self.pad_len = self.stride - remainder

        eff_len = self.seq_len + self.pad_len
        self.n_patches = (eff_len - self.patch_len) // self.stride + 1

        # Patch stem: Conv1d mapping patch_len to d_model for each channel independently
        self.patch_stem = nn.Conv1d(
            in_channels=1,
            out_channels=self.d_model,
            kernel_size=self.patch_len,
            stride=self.stride,
        )

        # Stacked ModernTCN blocks
        # Ensure kernel size is odd and does not exceed n_patches
        k = kernel_size if kernel_size % 2 == 1 else kernel_size - 1
        k = min(k, self.n_patches if self.n_patches % 2 == 1 else self.n_patches - 1)
        k = max(3, k)

        self.blocks = nn.ModuleList([
            ModernTCNBlock(
                c_in=self.c_in,
                d_model=self.d_model,
                kernel_size=k,
                ffn_ratio=ffn_ratio,
                dropout=dropout,
            )
            for _ in range(n_layers)
        ])

        # Flatten head: maps (d_model * n_patches) to pred_len for each variate
        self.head = nn.Linear(self.d_model * self.n_patches, self.pred_len)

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

        # Step 2: Temporal Padding if required
        if self.pad_len > 0:
            x_pad = F.pad(x_norm, (0, 0, 0, self.pad_len), mode="replicate")
        else:
            x_pad = x_norm

        # Step 3: Patch Stem
        # Reshape to (B * C, 1, eff_len)
        x_reshaped = x_pad.permute(0, 2, 1).reshape(B * C, 1, -1)
        patches = self.patch_stem(x_reshaped)  # (B * C, D, N)
        patches = patches.reshape(B, C, self.d_model, self.n_patches)  # (B, C, D, N)

        # Step 4: Pass through ModernTCN Blocks
        h = patches
        for block in self.blocks:
            h = block(h)

        # Step 5: Flatten Head
        # Flatten patches: (B, C, D * N)
        h_flat = h.reshape(B, C, self.d_model * self.n_patches)
        y_all = self.head(h_flat).permute(0, 2, 1)  # (B, H, C)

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
