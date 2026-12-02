# -*- coding: utf-8 -*-
"""
iTransformer: Inverted Transformers Are Effective for Time Series Forecasting (Liu et al., ICLR 2024).
Tokenizes entire individual series lookback windows as variable tokens,
applying multi-head self-attention across variates and feed-forward networks across time.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class iTransformer(nn.Module):
    """
    iTransformer architecture for multivariate and univariate time-series forecasting.

    Supports:
    - M -> S: c_in=7, c_out=1 (inverted attention across 7 variables, outputs target OT)
    - S -> S: c_in=1, c_out=1 (univariate self-attention token)
    - M -> M: c_in=7, c_out=7
    """

    def __init__(
        self,
        c_in: int = 7,
        c_out: int = 1,
        seq_len: int = 336,
        pred_len: int = 96,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 256,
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

        # Inverted embedding: maps lookback length L to latent token dimension D
        self.enc_embedding = nn.Linear(self.seq_len, self.d_model)

        # Multi-head self-attention encoder over variable tokens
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

        # Projection head: maps latent dimension D to forecast horizon H
        self.projector = nn.Linear(self.d_model, self.pred_len)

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

        # Step 1: Invertible Instance Normalization (per-variate)
        if self.use_norm:
            mean = x_in.mean(dim=1, keepdim=True).detach()
            stdev = torch.sqrt(torch.var(x_in, dim=1, keepdim=True, unbiased=False) + self.eps).detach()
            x_norm = (x_in - mean) / stdev
        else:
            x_norm = x_in
            mean = torch.zeros(B, 1, C, device=x.device, dtype=x.dtype)
            stdev = torch.ones(B, 1, C, device=x.device, dtype=x.dtype)

        # Step 2: Inverted Dimension Permutation: (B, L, C) -> (B, C, L)
        # Each channel/variable is treated as a single token of length L
        x_inv = x_norm.permute(0, 2, 1)

        # Step 3: Embed lookback window L into token representation D
        enc_out = self.enc_embedding(x_inv)  # (B, C, D)

        # Step 4: Multi-Head Self-Attention across variate tokens
        enc_out = self.encoder(enc_out)      # (B, C, D)

        # Step 5: Linear Projection from D to forecast horizon H
        proj_out = self.projector(enc_out)   # (B, C, H)

        # Step 6: Permute back to standard temporal format: (B, H, C)
        y_all = proj_out.permute(0, 2, 1)

        # Step 7: Channel selection & Denormalization
        if self.c_out == 1 and C > 1:
            # M -> S: extract final target channel OT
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


# Alias for capitalization flexibility
ITransformer = iTransformer
