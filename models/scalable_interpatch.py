# -*- coding: utf-8 -*-
"""
Scalable Inter-Patch Token Mixing.
Reference: ModernTCN (ICLR 2024), PatchMixer (2024).

Replaces dense O(D N^2) cross-patch matrix projections with factorized
depthwise separable multi-scale 1D convolutions across the patch sequence axis N.
Complexity is strictly O(D * N * sum(K_p)), eliminating quadratic patch scaling
for long-lookback contexts (e.g. L=336, 720).
"""

from typing import Sequence, Union
import torch
import torch.nn as nn


class ScalableInterPatchMixing(nn.Module):
    """
    Scalable Depthwise Separable Cross-Patch Mixing.

    Parameters
    ----------
    n_patches : int
        Number of patch tokens (used for shape metadata / validation).
    d_model : int
        Embedding / feature dimension D.
    kernel_sizes : int or Sequence[int]
        Convolution kernel sizes along patch axis N (default: (3, 5)).
    drop : float
        Dropout probability applied to mixed representations (default: 0.05).
    init_gate : float
        Initial value for learnable residual logit gate (default: -2.0 -> sigmoid ~0.12).
    """

    def __init__(
        self,
        n_patches: int,
        d_model: int,
        kernel_sizes: Union[int, Sequence[int]] = (3, 5),
        drop: float = 0.05,
        init_gate: float = -2.0,
    ) -> None:
        super().__init__()
        self.n_patches = n_patches
        self.d_model = d_model

        if isinstance(kernel_sizes, int):
            self.kernel_sizes = (kernel_sizes,)
        else:
            self.kernel_sizes = tuple(kernel_sizes)

        # Pre-LayerNorm for gradient stability
        self.ln = nn.LayerNorm(d_model)

        # Depthwise 1D convolutions along patch sequence dimension N (groups = d_model)
        self.dw_convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=d_model,
                out_channels=d_model,
                kernel_size=k,
                padding=k // 2,
                groups=d_model,
                bias=False,
            )
            for k in self.kernel_sizes
        ])

        # Pointwise channel projection if multi-scale branches, or identity if single
        n_branches = len(self.kernel_sizes)
        if n_branches > 1:
            self.proj = nn.Linear(d_model * n_branches, d_model, bias=False)
            nn.init.xavier_uniform_(self.proj.weight)
        else:
            self.proj = nn.Identity()

        self.drop = nn.Dropout(drop)
        # Learnable residual gate scalar (or broadcastable vector)
        self.gate = nn.Parameter(torch.tensor(float(init_gate)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for cross-patch mixing.

        Parameters
        ----------
        x : torch.Tensor
            Input patch tokens of shape (B, N, D).

        Returns
        -------
        out : torch.Tensor
            Mixed patch tokens with residual connection of shape (B, N, D).
        """
        residual = x
        # Pre-LayerNorm: (B, N, D)
        h = self.ln(x)

        # Transpose to (B, D, N) for 1D convolution along patch axis N
        h_trans = h.transpose(1, 2)

        branch_outs = [conv(h_trans) for conv in self.dw_convs]

        if len(branch_outs) > 1:
            # Concatenate along channel dimension: (B, D * n_branches, N)
            cat_h = torch.cat(branch_outs, dim=1).transpose(1, 2)  # (B, N, D * n_branches)
            mixed = self.proj(cat_h)                               # (B, N, D)
        else:
            mixed = branch_outs[0].transpose(1, 2)                 # (B, N, D)

        gated = torch.sigmoid(self.gate) * self.drop(mixed)
        return residual + gated

    def compute_theoretical_flops(self, B: int, N: int, D: int) -> int:
        """
        Theoretical floating-point operations:
        - LayerNorm: 2 * B * N * D
        - Depthwise Conv: 2 * B * D * N * sum(kernel_sizes)
        - Projection: 2 * B * N * D * (D * len(kernel_sizes)) if multi-branch
        - Gating & residual: 3 * B * N * D
        Total FLOPs is strictly O(D * N).
        """
        ln_flops = 2 * B * N * D
        dw_flops = 2 * B * D * N * sum(self.kernel_sizes)
        proj_flops = (
            2 * B * N * D * (D * len(self.kernel_sizes))
            if len(self.kernel_sizes) > 1
            else 0
        )
        gate_flops = 3 * B * N * D
        return ln_flops + dw_flops + proj_flops + gate_flops
