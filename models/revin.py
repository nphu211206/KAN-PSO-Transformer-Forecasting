# -*- coding: utf-8 -*-
"""
Reversible Instance Normalization (RevIN) with Exact Learned Affine Inversion.
Reference: Kim et al., "Reversible Instance Normalization for Accurate Time-Series
Forecasting against Distribution Shift", ICLR 2022.

Enhanced Master Implementation:
  - Exact learned per-channel affine parameters (gamma, beta).
  - Safe denominator protection preventing division-by-zero or gradient singularity.
  - Explicit detachment of empirical mean and variance to prevent distribution manipulation.
  - Flexible interface supporting both clean internal caching and stateless (mean, stdev) passing.
  - Target channel slicing for Multivariate-to-Univariate (M -> S) denormalization without broadcast error.
  - Full support for multi-channel signals (C >= 1) and 2D/3D tensor shapes.
"""

from typing import Optional, Sequence, Tuple, Union
import torch
import torch.nn as nn


class RevIN(nn.Module):
    """
    Reversible Instance Normalization (RevIN).

    Parameters
    ----------
    num_features : int
        Number of input channels/features (default: 1).
    eps : float
        Numerical epsilon added to variance to prevent division by zero (default: 1e-5).
    affine : bool
        Whether to learn per-channel scale (gamma) and shift (beta) (default: True).
    subtract_last : bool
        If True, normalizes by subtracting the final lookback step instead of mean
        (similar to Non-stationary Transformer / NLinear) (default: False).
    safe_gamma_eps : float
        Lower bound clamp for absolute value of gamma in denormalization (default: 1e-4).
    """

    def __init__(
        self,
        num_features: int = 1,
        eps: float = 1e-5,
        affine: bool = True,
        subtract_last: bool = False,
        safe_gamma_eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        self.safe_gamma_eps = safe_gamma_eps

        if self.affine:
            self.gamma = nn.Parameter(torch.ones(1, 1, num_features))
            self.beta = nn.Parameter(torch.zeros(1, 1, num_features))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)

        # Internal statistical cache (detached)
        self.mean: Optional[torch.Tensor] = None
        self.stdev: Optional[torch.Tensor] = None

    def _get_safe_gamma(self) -> torch.Tensor:
        """
        Compute safe denominator gamma:
        safe_gamma = sign(gamma) * max(|gamma|, safe_gamma_eps)
        Guarantees non-zero denominator and prevents extreme gradient explosion.
        """
        safe_sign = torch.where(self.gamma >= 0.0, torch.ones_like(self.gamma), -torch.ones_like(self.gamma))
        safe_abs = torch.clamp(self.gamma.abs(), min=self.safe_gamma_eps)
        return safe_sign * safe_abs

    def normalize(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Explicit stateless normalization.
        Returns:
            x_norm: normalized tensor
            (mean, stdev): detached statistical moments
        """
        is_2d = x.dim() == 2
        if is_2d:
            x = x.unsqueeze(-1)

        if self.subtract_last:
            mean = x[:, -1:, :].detach()
        else:
            mean = x.mean(dim=1, keepdim=True).detach()

        var = x.var(dim=1, keepdim=True, unbiased=False)
        stdev = torch.sqrt(var + self.eps).detach()

        x_norm = (x - mean) / stdev

        if self.affine:
            x_norm = x_norm * self.gamma + self.beta

        # Cache internally as well
        self.mean = mean
        self.stdev = stdev

        if is_2d:
            x_norm = x_norm.squeeze(-1)

        return x_norm, (mean, stdev)

    def denormalize(
        self,
        x: torch.Tensor,
        stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        target_slice: Optional[Union[int, slice, Sequence[int]]] = None,
    ) -> torch.Tensor:
        """
        Exact inverse denormalization with optional target channel slicing.
        Inverts affine transformation: Y_unaffine = (Y - beta) / safe_gamma
        Inverts statistical scaling:   Y_physical = Y_unaffine * stdev + mean
        """
        is_2d = x.dim() == 2
        if is_2d:
            x = x.unsqueeze(-1)

        if stats is not None:
            mean, stdev = stats
        else:
            if self.mean is None or self.stdev is None:
                raise RuntimeError(
                    "RevIN denormalize called without stats and no prior forward('norm') stats cached."
                )
            mean, stdev = self.mean, self.stdev

        # Target channel slicing for M -> S
        if target_slice is not None:
            if isinstance(target_slice, int):
                target_slice = slice(target_slice, target_slice + 1 if target_slice != -1 else None)
            mean = mean[:, :, target_slice]
            stdev = stdev[:, :, target_slice]

        if self.affine:
            safe_gamma = self._get_safe_gamma()
            beta = self.beta
            if target_slice is not None:
                safe_gamma = safe_gamma[:, :, target_slice]
                beta = beta[:, :, target_slice]
            x = (x - beta) / safe_gamma

        x = x * stdev + mean

        if is_2d:
            x = x.squeeze(-1)

        return x

    def forward(
        self,
        x: torch.Tensor,
        mode: str = "norm",
        stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_stats: bool = False,
        target_slice: Optional[Union[int, slice, Sequence[int]]] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Unified forward method supporting 'norm' and 'denorm' modes.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, L, C) or (B, L).
        mode : str
            'norm' for input normalization, 'denorm' for output denormalization.
        stats : tuple, optional
            Explicit (mean, stdev) tuple for stateless denormalization.
        return_stats : bool
            If True and mode == 'norm', returns (x_norm, (mean, stdev)).
            If False and mode == 'norm', returns x_norm (caches stats internally).
        target_slice : int, slice, or sequence of ints, optional
            Channel slice to apply during denormalization (e.g. -1 for M -> S).
        """
        if mode == "norm":
            x_norm, stats_out = self.normalize(x)
            if return_stats:
                return x_norm, stats_out
            return x_norm

        elif mode == "denorm":
            return self.denormalize(x, stats=stats, target_slice=target_slice)

        else:
            raise NotImplementedError(
                f"Unsupported RevIN mode '{mode}'. Choose 'norm' or 'denorm'."
            )
