# -*- coding: utf-8 -*-
"""
Multi-Scale Harmonic Dyadic Wavelet Filter Bank and Positional Mixing.
References:
  - Mallat, "A Wavelet Tour of Signal Processing", Academic Press, 1999.
  - Bozorgasl & Chen, "Wav-KAN: Wavelet Kolmogorov-Arnold Networks", 2024.

Architectural Innovations:
  1. Dyadic Harmonic Octave Scaling: omega_{k, d} = omega_{0, d} * 2^((k - (K-1)/2) * gamma_d)
  2. Per-Channel Learnable Parameters: Channel-specific base frequency omega_0 in R^{D x 1}
     and octave dilation exponent gamma in R^{D x 1}.
  3. Continuous Wavelet Family Support: Morlet (Gabor atom), Mexican Hat (Ricker), and
     Derivative of Gaussian (DoG).
  4. Positional Mixing: Learnable patch positional embedding + non-linear MLP dynamically
     modulating wavelet coefficients per temporal patch position.
  5. Smooth Bounded Mapping: Infinitely differentiable (C^inf) smooth bounding
     z_smooth = c * tanh(z / c) (c = 5.0), replacing C^0 piecewise hard clipping
     clamp(-5.0, 5.0) to eliminate derivative jump discontinuities and vanishing
     gradients during extreme electrical load surges and thermal transients.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiWaveletFilterBank(nn.Module):
    """
    Multi-Scale Harmonic Dyadic Wavelet Filter Bank with Smooth Bounded Mapping.

    Parameters
    ----------
    d_model : int
        Feature / channel dimension D.
    K : int
        Number of dyadic octave scales (default: 5).
    omega0_init : float
        Initial base frequency omega_0 (default: 5.0).
    gamma_init : float
        Initial octave expansion exponent gamma (default: 0.25).
    wavelet_type : str
        Wavelet family: 'morlet', 'mexhat', or 'dog' (default: 'morlet').
    smooth_bound : float
        Smooth coordinate bounding parameter c in z_smooth = c * tanh(z / c) (default: 5.0).
        Guarantees C^inf smoothness and non-zero gradient flow across the entire real line.
    """

    def __init__(
        self,
        d_model: int,
        K: int = 5,
        omega0_init: float = 5.0,
        gamma_init: float = 0.25,
        wavelet_type: str = "morlet",
        smooth_bound: float = 5.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.K = K
        self.wavelet_type = wavelet_type.lower()
        self.smooth_bound = float(smooth_bound)

        # Per-channel learnable base frequency and octave dilation exponent
        self.omega0 = nn.Parameter(torch.full((d_model, 1), float(omega0_init)))
        self.gamma = nn.Parameter(torch.full((d_model, 1), float(gamma_init)))

        # Octave index grid: [-(K-1)/2, ..., +(K-1)/2]
        if K > 1:
            k_idx = torch.arange(K, dtype=torch.float32) - (K - 1) / 2.0
        else:
            k_idx = torch.zeros(1, dtype=torch.float32)

        self.register_buffer("k_idx", k_idx.unsqueeze(0))  # Shape: (1, K)

    def get_frequencies(self) -> torch.Tensor:
        """
        Compute effective frequencies omega_{d, k} across channels and octaves:
        omega_{d, k} = |omega_{0, d}| * 2^(gamma_d * k_idx_k)
        Shape: (d_model, K)
        """
        # Ensure positive base frequency for physical interpretability
        base_freq = self.omega0.abs() + 1e-5
        # Dyadic power expansion
        octaves = torch.pow(2.0, self.gamma * self.k_idx)
        return base_freq * octaves

    def forward(
        self, z: torch.Tensor, wavelet_type: Optional[str] = None
    ) -> torch.Tensor:
        """
        Forward evaluation of wavelet activations with smooth bounded mapping.

        Parameters
        ----------
        z : torch.Tensor
            Normalized coordinate tensor of shape (B, N, D, K).
        wavelet_type : str, optional
            Override default wavelet family ('morlet', 'mexhat', 'dog').

        Returns
        -------
        psi : torch.Tensor
            Wavelet activations of shape (B, N, D, K).
        """
        wtype = (wavelet_type or self.wavelet_type).lower()

        # Smooth bounded coordinate mapping: z_smooth = c * tanh(z / c)
        # Replaces piecewise C^0 hard clipping clamp(-5.0, 5.0)
        # Bounds Morlet Gaussian envelope to exp(-0.5 * c^2) = exp(-12.5) ~ 3.73e-6,
        # preventing exponential overflow/underflow while maintaining C^inf differentiability.
        if self.smooth_bound > 0.0:
            c = self.smooth_bound
            z_smooth = c * torch.tanh(z / c)
        else:
            z_smooth = z

        # Frequencies: (D, K) -> broadcastable to (1, 1, D, K)
        omegas = self.get_frequencies().unsqueeze(0).unsqueeze(0)

        if wtype == "morlet":
            # Morlet wavelet (real Gabor atom): exp(-0.5 * z_smooth^2) * cos(omega * z_smooth)
            return torch.exp(-0.5 * z_smooth**2) * torch.cos(omegas * z_smooth)

        elif wtype == "mexhat":
            # Mexican Hat (Ricker / 2nd Derivative of Gaussian): (1 - z^2) * exp(-0.5 * z^2)
            # Modulated across octaves by center frequency scaling
            scale_factor = omegas / (self.omega0.abs().unsqueeze(0).unsqueeze(0) + 1e-5)
            z_scaled = z_smooth * scale_factor
            return (1.0 - z_scaled**2) * torch.exp(-0.5 * z_scaled**2)

        elif wtype == "dog":
            # Derivative of Gaussian (DoG / First derivative): -z * exp(-0.5 * z^2)
            scale_factor = omegas / (self.omega0.abs().unsqueeze(0).unsqueeze(0) + 1e-5)
            z_scaled = z_smooth * scale_factor
            return -z_scaled * torch.exp(-0.5 * z_scaled**2)

        else:
            raise ValueError(
                f"Unknown wavelet type: {wtype}. Choose 'morlet', 'mexhat', or 'dog'."
            )


class WaveletPositionalMixing(nn.Module):
    """
    Positional Mixing for Patch-Based Wavelet Neural Networks.
    Combines learnable patch positional embeddings with dynamic coefficient MLP:
    c_{n, d, k} = c_s_{d, k} + Delta c_{n, k}

    Parameters
    ----------
    max_patches : int
        Maximum number of patch tokens (default: 64).
    d_model : int
        Embedding dimension D.
    K : int
        Number of wavelet octave scales (default: 5).
    embed_dim : int
        Intermediate positional embedding dimension (default: 16).
    """

    def __init__(
        self,
        max_patches: int = 64,
        d_model: int = 32,
        K: int = 5,
        embed_dim: int = 16,
    ) -> None:
        super().__init__()
        self.max_patches = max_patches
        self.d_model = d_model
        self.K = K

        self.pos_embed = nn.Embedding(max_patches, embed_dim)
        self.coeff_mlp = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.GELU(),
            nn.Linear(32, K),
        )

        # Initialize MLP output close to zero for smooth warmup
        nn.init.uniform_(self.coeff_mlp[-1].weight, -0.001, 0.001)
        nn.init.zeros_(self.coeff_mlp[-1].bias)

        # Static per-channel per-octave wavelet coefficients
        self.c_s = nn.Parameter(torch.zeros(d_model, K))

    def forward(self, n_patches: int, device: torch.device) -> torch.Tensor:
        """
        Compute patch-specific wavelet coefficients.

        Parameters
        ----------
        n_patches : int
            Current sequence patch count N <= max_patches.
        device : torch.device
            Target execution device.

        Returns
        -------
        c : torch.Tensor
            Wavelet coefficient tensor of shape (N, D, K).
        """
        pos = torch.arange(n_patches, device=device)
        pos_emb = self.pos_embed(pos)            # (N, embed_dim)
        delta_c = self.coeff_mlp(pos_emb)        # (N, K)

        # Broadcast static c_s (D, K) and delta_c (N, K) -> (N, D, K)
        c = self.c_s.unsqueeze(0) + delta_c.unsqueeze(1)
        return c
