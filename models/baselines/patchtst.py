# -*- coding: utf-8 -*-
"""
PatchTST: A Time Series is Worth 64 Words: Long-term Forecasting with Transformers
(Nie et al., ICLR 2023).
Pure PyTorch implementation featuring channel-independent patch unfolding,
learnable positional encoding, Pre-LN Transformer encoder, and linear flatten head.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchTST(nn.Module):
    """
    PatchTST forecasting model for long-term multivariate and univariate time series.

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
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 128,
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

        # Compute padding for patch unfolding
        self.pad_len = 0
        if self.seq_len < self.patch_len:
            self.pad_len = self.patch_len - self.seq_len
        else:
            rem = (self.seq_len - self.patch_len) % self.stride
            if rem != 0:
                self.pad_len = self.stride - rem

        eff_len = self.seq_len + self.pad_len
        self.n_patches = (eff_len - self.patch_len) // self.stride + 1

        # Patch projection to latent dimension d_model
        self.patch_embed = nn.Linear(self.patch_len, self.d_model)

        # Learnable positional embeddings across patch tokens
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches, self.d_model) * 0.02)

        # Pre-LN Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=e_layers,
            enable_nested_tensor=False,
        )

        # Linear Flatten Head: maps (n_patches * d_model) -> pred_len
        self.head = nn.Linear(self.n_patches * self.d_model, self.pred_len)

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

        # Step 2: Temporal Padding
        if self.pad_len > 0:
            x_pad = F.pad(x_norm, (0, 0, 0, self.pad_len), mode="replicate")
        else:
            x_pad = x_norm

        # Step 3: Channel-Independent Patch Unfolding
        # Permute to (B, C, L_eff) -> reshape to (B * C, L_eff)
        x_flat = x_pad.permute(0, 2, 1).reshape(B * C, -1)
        # Unfold along time axis: (B * C, N, P)
        patches = x_flat.unfold(dimension=-1, size=self.patch_len, step=self.stride)

        # Step 4: Patch Embedding + Positional Encoding
        h = self.patch_embed(patches) + self.pos_embed  # (B * C, N, D)
        h = self.dropout(h)

        # Step 5: Transformer Encoder
        enc_out = self.encoder(h)  # (B * C, N, D)

        # Step 6: Flatten & Head Projection
        # Flatten patches: (B * C, N * D) -> project to (B * C, H)
        h_flat = enc_out.reshape(B * C, self.n_patches * self.d_model)
        y_proj = self.head(h_flat)  # (B * C, H)

        # Step 7: Reshape to (B, H, C)
        y_all = y_proj.reshape(B, C, self.pred_len).permute(0, 2, 1)

        # Step 8: Target Selection & Denormalization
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
