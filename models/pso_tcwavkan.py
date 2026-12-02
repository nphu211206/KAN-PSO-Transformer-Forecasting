# -*- coding: utf-8 -*-
"""
==============================================================================
PSO-TCWavKAN: Particle Swarm Optimized Temporal Convolutional Wavelet KAN
==============================================================================
Physics-informed multiscale wavelet Kolmogorov-Arnold network architecture
for power transformer thermal dynamics and non-stationary time-series forecasting.

Key Architectural Components:
  1. Reversible Instance Normalization (RevIN) with learned affine scaling
     (gamma, beta), detached moments, and safe epsilon-bounded denominator.
  2. Multi-Kernel Series Decomposition with configurable moving average kernels.
  3. Patch-Based Tokenization with scale-adaptive patch and stride lengths.
  4. Stacked Pre-LayerNorm TC-WavKAN Blocks:
     - Local 1D depthwise context mixing (Conv1d groups=D)
     - Continuous dyadic Morlet wavelet filter bank with learnable base
       frequency (omega0) and octave dilation with C^inf smooth bounding
     - Dynamic patch positional mixing (MLP-modulated coefficients)
     - DropKAN stochastic basis edge regularization
     - Scalable O(D * N) depthwise separable cross-patch interaction
  5. Deep Cross-Channel Patch Mixer enabling inter-feature token interactions.
  6. Adaptive Dual FFT Spectral Projection Head with orthogonal real FFT
     and learnable soft-thresholding shrinkage.
  7. Cross-Channel Projections for trend, seasonal linear, and spectral heads
     supporting Multivariate-to-Univariate (M -> S), Multivariate-to-Multivariate (M -> M),
     and Univariate-to-Univariate (S -> S) forecasting.
  8. Multi-Channel Instance-Dependent Neural Router satisfying Proposition 1
     (Asymptotic Linear Structural Recovery to Multi-Kernel DLinear as g(x) -> 0).
  9. Target-Aware Exact Inverse Affine Denormalization restoring physical engineering scale.
"""

from typing import Optional, Sequence, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.revin import RevIN
from models.wavelet_filter_bank import MultiWaveletFilterBank, WaveletPositionalMixing
from models.scalable_interpatch import ScalableInterPatchMixing


class MultiKernelSeriesDecomposition(nn.Module):
    """
    Multi-Kernel Series Decomposition Block.
    Extracts multi-frequency trends via moving average pooling across kernels.
    References: Autoformer (NeurIPS 2021), FEDformer (ICML 2022).
    """

    def __init__(self, kernel_sizes: Sequence[int] = (25, 49)) -> None:
        super().__init__()
        for k in kernel_sizes:
            if not isinstance(k, int) or k < 1 or k % 2 != 1:
                raise ValueError(f"Kernel size {k} must be an odd positive integer >= 3")
        self.kernel_sizes = tuple(kernel_sizes)
        self.pads = [k // 2 for k in self.kernel_sizes]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : torch.Tensor
            Normalized 1D temporal series of shape (B, L) or (B, 1, L).

        Returns
        -------
        trend : torch.Tensor
            Low-frequency trend component of shape (B, L).
        seasonal : torch.Tensor
            Zero-mean seasonal component of shape (B, L).
        """
        if x.dim() == 2:
            x_3d = x.unsqueeze(1)  # (B, 1, L)
        else:
            x_3d = x

        trends = []
        for k, p in zip(self.kernel_sizes, self.pads):
            xp = F.pad(x_3d, (p, p), mode="replicate")
            tr = F.avg_pool1d(xp, kernel_size=k, stride=1).squeeze(1)
            trends.append(tr)

        trend = torch.stack(trends, dim=0).mean(dim=0)
        orig = x_3d.squeeze(1)
        seasonal = orig - trend
        return trend, seasonal


class DropKAN(nn.Module):
    """
    DropKAN Regularization.
    Reference: Al-Ghaithi et al., 2024.
    Stochastically zeroes out wavelet basis edges during training to prevent
    co-adaptation of oscillatory basis functions.
    """

    def __init__(self, p: float = 0.05) -> None:
        super().__init__()
        p_val = float(p)
        if p_val < 0.0 or p_val >= 1.0:
            raise ValueError(f"DropKAN dropout probability p={p} must be in [0.0, 1.0)")
        self.p = p_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0:
            return x
        mask = (torch.rand_like(x) > self.p).float()
        return x * mask / (1.0 - self.p)


class CrossChannelPatchMixer(nn.Module):
    """
    Cross-Channel Token Mixing in Multiscale Wavelet Patch Space.
    Allows load covariates to exchange energy with Top-Oil Temperature tokens
    at each temporal patch position.
    """

    def __init__(self, c_in: int, d_model: int, drop: float = 0.05) -> None:
        super().__init__()
        self.c_in = c_in
        self.d_model = d_model
        if c_in > 1:
            self.channel_mlp = nn.Sequential(
                nn.Linear(c_in, c_in * 2),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(c_in * 2, c_in),
            )
            # Initialize gate negatively so mixing begins as a mild perturbation
            self.gate = nn.Parameter(torch.tensor(-2.0))
        else:
            self.channel_mlp = None

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        z : torch.Tensor
            Patch token tensor of shape (B, c_in, N, D).
        """
        if self.channel_mlp is None or self.c_in <= 1:
            return z

        # Transpose channel dimension to the last axis: (B, N, D, c_in)
        z_perm = z.permute(0, 2, 3, 1)
        delta = self.channel_mlp(z_perm).permute(0, 3, 1, 2)  # (B, c_in, N, D)
        return z + torch.sigmoid(self.gate) * delta


class AdaptiveDualFFTHead(nn.Module):
    """
    Adaptive Dual-Branch FFT Head with Soft-Thresholding Shrinkage.
    Fuses spatial patch representations with global seasonal frequency spectrum.
    """

    def __init__(
        self,
        d_model: int,
        sl: int,
        pl: int,
        log_alpha: float = -3.0,
    ) -> None:
        super().__init__()
        self.sl = sl
        self.pl = pl
        self.d_model = d_model

        # Time-domain patch projection: pool over N patches -> linear to pl
        self.time_proj = nn.Linear(d_model, pl)

        # Real FFT frequency grid size: sl // 2 + 1
        n_freq = sl // 2 + 1
        self.n_freq = n_freq

        # Learnable complex spectral filter in R^{n_freq x 2} (real, imag)
        self.spectral_weight = nn.Parameter(torch.randn(n_freq, 2) * 0.02)

        # Learnable log-alpha threshold for soft-shrinkage denoising
        self.log_alpha = nn.Parameter(torch.tensor(float(log_alpha)))

        # Frequency-to-time linear projection mapping spectral coefficients to horizon
        self.freq_proj = nn.Linear(sl, pl)

        # Fusion gate combining time-domain and frequency-domain branches
        self.gate_time = nn.Parameter(torch.tensor(0.0))
        self.gate_freq = nn.Parameter(torch.tensor(0.0))

    def _soft_threshold(self, mag: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """Element-wise soft-thresholding shrinkage operator."""
        return torch.sign(mag) * F.relu(torch.abs(mag) - alpha)

    def forward(self, z: torch.Tensor, x_seas: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        z : torch.Tensor
            Deep patch tokens of shape (B_flat, N, D).
        x_seas : torch.Tensor
            Seasonal residual series of shape (B_flat, L).

        Returns
        -------
        out : torch.Tensor
            Forecasted seasonal component of shape (B_flat, pl).
        """
        # Branch A: Time-Domain Patch Representation
        # Global average pool over patches N: (B_flat, N, D) -> (B_flat, D)
        z_pooled = z.mean(dim=1)
        y_time = self.time_proj(z_pooled)  # (B_flat, pl)

        # Branch B: Frequency-Domain Spectral Representation
        # Real FFT along temporal dimension: (B_flat, L) -> (B_flat, n_freq) complex
        X_f = torch.fft.rfft(x_seas, dim=-1)

        # Complex multiplication with learnable spectral filter
        W_complex = torch.view_as_complex(self.spectral_weight)  # (n_freq,)
        X_filtered = X_f * W_complex.unsqueeze(0)

        # Soft-thresholding shrinkage denoising in frequency magnitude domain
        alpha = F.softplus(self.log_alpha)
        mag = torch.abs(X_filtered)
        phase = torch.angle(X_filtered)
        mag_shrunk = self._soft_threshold(mag, alpha)
        X_shrunk = torch.polar(mag_shrunk, phase)

        # Inverse real FFT back to time domain: (B_flat, n_freq) -> (B_flat, L)
        x_spectral = torch.fft.irfft(X_shrunk, n=self.sl, dim=-1)
        y_freq = self.freq_proj(x_spectral)  # (B_flat, pl)

        # Gated convex fusion
        w_t = torch.sigmoid(self.gate_time)
        w_f = torch.sigmoid(self.gate_freq)
        norm = w_t + w_f + 1e-6
        return (w_t * y_time + w_f * y_freq) / norm


class InstanceAdaptiveRouter(nn.Module):
    """
    Instance-Adaptive Neural Routing Gate g(x) in (0, 1)^{H x C_out}.
    Evaluates multi-channel non-stationarity to dynamically blend linear and WavKAN forecasts.
    Guarantees Proposition 1 (Asymptotic Linear Structural Recovery).
    """

    def __init__(
        self,
        sl: int,
        pl: int,
        c_in: int = 1,
        c_out: int = 1,
        hidden_dim: int = 32,
        init_bias: float = -0.5,
    ) -> None:
        super().__init__()
        self.sl = sl
        self.pl = pl
        self.c_in = c_in
        self.c_out = c_out

        in_dim = sl * c_in
        out_dim = pl * c_out

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        # Initialize final projection with small weights so router activates smoothly
        nn.init.uniform_(self.mlp[-1].weight, -0.01, 0.01)
        nn.init.constant_(self.mlp[-1].bias, float(init_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input series of shape (B, L, C_in) or (B, L).

        Returns
        -------
        g : torch.Tensor
            Routing coefficient tensor of shape (B, pl, C_out) or (B, pl) if 2D input.
        """
        is_2d = x.dim() == 2
        B = x.shape[0]
        x_flat = x.reshape(B, -1)
        g_flat = torch.sigmoid(self.mlp(x_flat))
        g = g_flat.view(B, self.pl, self.c_out)
        if is_2d and self.c_out == 1:
            g = g.squeeze(-1)
        return g


class TCWavKANBlock(nn.Module):
    """
    Pre-LayerNorm TC-WavKAN Neural Block.

    Architectural Blueprint:
      - Pre-LayerNorm for unbroken identity gradient flow in deep stacks.
      - Local 1D depthwise context mixing (groups=D).
      - Multi-Scale Dyadic Harmonic Wavelet Filter Bank with C^inf smooth bounding.
      - Patch positional mixing (dynamic coefficient modulation).
      - Feature-level learnable gating parameter gate_wav in R^{1 x 1 x D}.
      - DropKAN edge dropout.
      - Scalable O(D * N) depthwise separable cross-patch interaction.
    """

    def __init__(
        self,
        d_model: int,
        n_patches: int,
        K: int = 5,
        drop: float = 0.05,
        omega0: float = 5.0,
        gamma_init: float = 0.25,
        log_scale: float = -1.0,
        wavelet_type: str = "morlet",
        use_harmonic_bank: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_patches = n_patches
        self.K = K if use_harmonic_bank else 1
        self.use_harmonic_bank = use_harmonic_bank
        self.wavelet_type = wavelet_type

        # Pre-LayerNorm
        self.norm_in = nn.LayerNorm(d_model)

        # Local temporal context mixing (groups=d_model)
        self.dwconv = nn.Conv1d(
            d_model, d_model, kernel_size=5, padding=2, groups=d_model, bias=False
        )

        # Wavelet translation mu (D, K) and log-scale ls (D, K)
        eff_K = self.K
        if eff_K > 1:
            mu_init = torch.linspace(-2.0, 2.0, eff_K).unsqueeze(0).expand(d_model, -1).clone()
        else:
            mu_init = torch.zeros(d_model, 1)

        self.mu = nn.Parameter(mu_init)
        self.ls = nn.Parameter(torch.full((d_model, eff_K), float(log_scale)))

        # Multi-scale wavelet filter bank with C^inf smooth bounding
        self.wavelet_bank = MultiWaveletFilterBank(
            d_model=d_model,
            K=eff_K,
            omega0_init=omega0,
            gamma_init=gamma_init,
            wavelet_type=wavelet_type,
            smooth_bound=5.0,
        )

        # Dynamic patch positional mixing
        self.pos_mixing = WaveletPositionalMixing(
            max_patches=n_patches + 16,
            d_model=d_model,
            K=eff_K,
            embed_dim=16,
        )

        # Feature-level gating vector in R^{1 x 1 x D}
        self.gate_wav = nn.Parameter(torch.full((1, 1, d_model), -3.0))

        # Output projection and regularization
        self.proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.xavier_uniform_(self.proj.weight)
        self.dropkan = DropKAN(drop)

        # Scalable cross-patch token mixer O(D * N)
        self.inter_patch = ScalableInterPatchMixing(
            n_patches=n_patches,
            d_model=d_model,
            kernel_sizes=(3, 5),
            drop=drop,
            init_gate=-2.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Patch token representations of shape (B, N, D).

        Returns
        -------
        out : torch.Tensor
            Transformed patch tokens of shape (B, N, D).
        """
        # Pre-LayerNorm
        xn = self.norm_in(x)

        # Local context mixing: (B, N, D) -> (B, D, N) -> Conv1d -> (B, N, D)
        local = self.dwconv(xn.transpose(1, 2)).transpose(1, 2)
        xr = xn + local

        B, N, D = xr.shape

        # Positional wavelet coefficients: (N, D, K)
        c = self.pos_mixing(N, xr.device)

        # Normalized coordinates: z = (xr - mu) / sigma in (B, N, D, K)
        sigma = F.softplus(self.ls) + 1e-4  # (D, K)
        z = (xr.unsqueeze(-1) - self.mu) / sigma

        # Wavelet evaluation: (B, N, D, K)
        psi = self.wavelet_bank(z, self.wavelet_type)

        # Weighted combination across K octaves: (B, N, D)
        wav = (c.unsqueeze(0) * psi).sum(dim=-1)
        wav = self.dropkan(wav)

        # Feature-selective gating + linear projection
        wav_gated = torch.sigmoid(self.gate_wav) * self.proj(wav)

        # Scalable cross-patch mixing: returns xr + gated_patch
        x_patch_mixed = self.inter_patch(xr)
        delta_patch = x_patch_mixed - xr

        # Clean Pre-LayerNorm additive residual
        return x + wav_gated + delta_patch


# Backward-compatibility class alias
TCWavKANBlock_Master = TCWavKANBlock


class PSOTCWavKAN(nn.Module):
    """
    PSOTCWavKAN: Particle Swarm Optimized Temporal Convolutional Wavelet KAN.

    Mathematical Guarantees:
      - Proposition 1 (Asymptotic Linear Structural Recovery):
        lim_{g(x) -> 0} Y_norm = Y_trend_lin + Y_seas_lin = MultiDLinear(X_norm).
      - Reversible Instance Normalization with Target Channel Slicing:
        Y_physical = RevIN_denorm(Y_norm; stats, gamma, beta, target_slice)
      - Cross-Channel Load-Thermal Dynamics:
        True token interaction linking 6 load covariates to Top-Oil Temperature.
      - Computational Scalability:
        Inter-patch interaction complexity is strictly O(D * N).

    Parameters
    ----------
    sl : int
        Input sequence lookback length L (e.g. 96, 336).
    pl : int
        Prediction forecast horizon H (e.g. 96, 192, 336, 720).
    d_model : int
        Patch embedding feature dimension D (default: 32).
    n_layers : int
        Number of stacked TC-WavKAN blocks (default: 2).
    K : int
        Number of dyadic wavelet harmonic octaves (default: 5).
    drop : float
        DropKAN and mixing dropout probability (default: 0.05).
    omega0 : float
        Initial base wavelet frequency (default: 5.0).
    gamma_init : float
        Initial octave expansion exponent (default: 0.25).
    log_scale : float
        Initial log-scale parameter (default: -1.0).
    log_alpha : float
        Initial log-alpha shrinkage threshold for dual head (default: -3.0).
    wavelet_type : str
        Wavelet family: 'morlet', 'mexhat', or 'dog' (default: 'morlet').
    use_harmonic_bank : bool
        If True, use K-octave filter bank; if False, single-frequency K=1 ablation (default: True).
    kernel_sizes : Sequence[int]
        Trend moving-average kernel sizes (default: (25, 49)).
    use_router : bool
        If True, dynamic neural router g(x); if False, fixed g=0.5 ablation (default: True).
    patch_size : int, optional
        Temporal patch length P (default: 16 if sl <= 96 else 24).
    stride : int, optional
        Patch stride S (default: 8 if sl <= 96 else 12).
    affine_revin : bool
        Whether to learn affine (gamma, beta) in RevIN (default: True).
    num_features : int
        Input channel count C (default: 1).
    c_in : int, optional
        Input channel count override (default: None, falls back to num_features).
    c_out : int, optional
        Output channel count override (default: None, falls back to 1 if c_in==1 else c_in).
    target_idx : int
        Target channel index for M -> S denormalization (default: -1, Top-Oil Temperature).
    channel_mixing : bool
        Whether to enable cross-channel patch and linear mixing (default: True).
    """

    def __init__(
        self,
        sl: int = 96,
        pl: int = 96,
        d_model: int = 32,
        n_layers: int = 2,
        K: int = 5,
        drop: float = 0.05,
        omega0: float = 5.0,
        gamma_init: float = 0.25,
        log_scale: float = -1.0,
        log_alpha: float = -3.0,
        wavelet_type: str = "morlet",
        use_harmonic_bank: bool = True,
        kernel_sizes: Sequence[int] = (25, 49),
        use_router: bool = True,
        patch_size: Optional[int] = None,
        stride: Optional[int] = None,
        affine_revin: bool = True,
        num_features: int = 1,
        c_in: Optional[int] = None,
        c_out: Optional[int] = None,
        target_idx: int = -1,
        channel_mixing: bool = True,
    ) -> None:
        super().__init__()
        self.sl = sl
        self.pl = pl
        self.d_model = d_model
        self.n_layers = n_layers
        self.use_router = use_router
        self.c_in = int(c_in if c_in is not None else num_features)
        self.num_features = self.c_in
        if c_out is not None:
            self.c_out = int(c_out)
        else:
            self.c_out = 1 if self.c_in == 1 else self.c_in
        self.target_idx = target_idx
        self.channel_mixing = channel_mixing

        # 1. Exact Reversible Instance Normalization
        self.revin = RevIN(num_features=self.c_in, affine=affine_revin)

        # 2. Multi-Kernel Series Decomposition
        self.decomp = MultiKernelSeriesDecomposition(kernel_sizes=kernel_sizes)

        # 3. Direct Linear Baseline Pathways (Guarantees Proposition 1)
        self.trend_linear = nn.Linear(sl, pl)
        self.seas_linear = nn.Linear(sl, pl)
        self.trend_time = self.trend_linear
        self.seas_time = self.seas_linear

        # Cross-channel linear projection layers (required when c_in != c_out, e.g. M -> S)
        if self.c_in != self.c_out:
            self.trend_channel = nn.Linear(self.c_in, self.c_out)
            self.seas_channel = nn.Linear(self.c_in, self.c_out)
            self.head_channel = nn.Linear(self.c_in, self.c_out)
        else:
            self.trend_channel = None
            self.seas_channel = None
            self.head_channel = None

        # 4. Patch Tokenization
        self.patch_size = patch_size or (16 if sl <= 96 else 24)
        self.patch_len = self.patch_size
        self.stride = stride or (8 if sl <= 96 else 12)
        if self.sl < self.patch_len:
            raise ValueError(f"Input sequence length L={self.sl} must be >= patch length {self.patch_len}")
        n_patches = (sl - self.patch_size) // self.stride + 1
        self.n_patches = n_patches

        self.patch_embed = nn.Linear(self.patch_size, d_model)

        # 5. Stacked Pre-LayerNorm TC-WavKAN Blocks
        self.blocks = nn.ModuleList([
            TCWavKANBlock(
                d_model=d_model,
                n_patches=n_patches,
                K=K,
                drop=drop,
                omega0=omega0,
                gamma_init=gamma_init,
                log_scale=log_scale,
                wavelet_type=wavelet_type,
                use_harmonic_bank=use_harmonic_bank,
            )
            for _ in range(n_layers)
        ])

        # 6. Deep Cross-Channel Token Mixer
        if self.c_in > 1 and self.channel_mixing:
            self.cross_channel_mixer = CrossChannelPatchMixer(
                c_in=self.c_in, d_model=d_model, drop=drop
            )
        else:
            self.cross_channel_mixer = None

        # 7. Adaptive Dual FFT Spectral Head
        self.head = AdaptiveDualFFTHead(
            d_model=d_model, sl=sl, pl=pl, log_alpha=log_alpha
        )

        # 8. Instance-Adaptive Router
        if use_router:
            self.router = InstanceAdaptiveRouter(
                sl=sl, pl=pl, c_in=self.c_in, c_out=self.c_out
            )
        else:
            self.router = None

        self.fixed_g = 0.5  # Fixed value when use_router=False

        # Manual gate override hook for Proposition 1 validation
        self._forced_gate: Optional[float] = None

    def set_forced_gate(self, gate_val: Optional[float]) -> None:
        """Force router gate g(x) to a fixed scalar (e.g. 0.0 for Proposition 1)."""
        self._forced_gate = gate_val

    def forward(
        self,
        x: torch.Tensor,
        target_slice: Optional[Union[int, slice, Sequence[int]]] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input series of shape (B, L, C) or (B, L).
        target_slice : Optional[Union[int, slice, Sequence[int]]]
            Target channel slice/indices for RevIN denormalization (default: None,
            falling back to self.target_idx when c_in > 1 and c_out == 1).

        Returns
        -------
        y : torch.Tensor
            Forecast series of shape (B, pl, C_out) or (B, pl).
        """
        is_2d = x.dim() == 2
        if is_2d:
            x = x.unsqueeze(-1)  # (B, L, 1)

        B, L, C = x.shape
        if L < self.patch_len:
            raise ValueError(f"Input sequence length L={L} must be >= patch length {self.patch_len}")

        # Step 1: RevIN Affine Normalization with explicit statistical moments
        x_norm, stats = self.revin(x, mode="norm", return_stats=True)

        # Step 2: Multi-Kernel Series Decomposition along temporal axis
        # (B, L, C) -> (B, C, L) -> (B*C, L)
        x_norm_bc = x_norm.permute(0, 2, 1).reshape(B * C, L)
        x_trend_bc, x_seas_bc = self.decomp(x_norm_bc)  # (B*C, L), (B*C, L)

        # Step 3: Trend Projection
        # Time projection: (B*C, L) -> (B*C, pl) -> (B, C, pl) -> (B, pl, C)
        y_trend_t = self.trend_linear(x_trend_bc).view(B, C, self.pl).permute(0, 2, 1)
        if self.trend_channel is not None:
            y_trend = self.trend_channel(y_trend_t)  # (B, pl, C_out)
        else:
            y_trend = y_trend_t

        # Step 4: Seasonal Linear Projection (Proposition 1 Baseline)
        y_seas_lin_t = self.seas_linear(x_seas_bc).view(B, C, self.pl).permute(0, 2, 1)
        if self.seas_channel is not None:
            y_seas_lin = self.seas_channel(y_seas_lin_t)  # (B, pl, C_out)
        else:
            y_seas_lin = y_seas_lin_t

        # Step 5: Patch Tokenization along temporal axis
        patches = x_seas_bc.unfold(-1, self.patch_size, self.stride)  # (B*C, N, P)
        z = self.patch_embed(patches)                                  # (B*C, N, D)

        # Step 6: Stacked Pre-LN TC-WavKAN Blocks
        for blk in self.blocks:
            z = blk(z)

        # Step 7: Deep Cross-Channel Token Mixing
        if self.cross_channel_mixer is not None:
            z = z.view(B, C, self.n_patches, self.d_model)
            z = self.cross_channel_mixer(z)
            z = z.view(B * C, self.n_patches, self.d_model)

        # Step 8: Adaptive Dual FFT Spectral Head
        y_seas_kan_bc = self.head(z, x_seas_bc)  # (B*C, pl)
        y_seas_kan_t = y_seas_kan_bc.view(B, C, self.pl).permute(0, 2, 1)  # (B, pl, C)
        if self.head_channel is not None:
            y_seas_kan = self.head_channel(y_seas_kan_t)  # (B, pl, C_out)
        else:
            y_seas_kan = y_seas_kan_t

        # Step 9: Neural Routing Convex Combination
        if self._forced_gate is not None:
            g = torch.full((B, self.pl, self.c_out), float(self._forced_gate), device=x.device)
        elif self.use_router and self.router is not None:
            g = self.router(x_norm)  # (B, pl, C_out)
        else:
            g = torch.full((B, self.pl, self.c_out), self.fixed_g, device=x.device)

        # Convex combination of linear and nonlinear seasonal predictions
        y_seas = (1.0 - g) * y_seas_lin + g * y_seas_kan  # (B, pl, C_out)

        # Combined normalized prediction
        y_norm = y_trend + y_seas                         # (B, pl, C_out)

        # Step 10: Target-Aware Exact Reversible Affine Denormalization
        if target_slice is not None:
            target_sl = target_slice
        else:
            target_sl = self.target_idx if (self.c_in > 1 and self.c_out == 1) else None
        y_physical = self.revin(y_norm, mode="denorm", stats=stats, target_slice=target_sl)

        if is_2d and self.c_out == 1:
            y_physical = y_physical.squeeze(-1)

        return y_physical

    def get_router_values(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute router gate values g(x) for diagnostic analysis.

        Parameters
        ----------
        x : torch.Tensor
            Input series of shape (B, L, C) or (B, L).

        Returns
        -------
        g : torch.Tensor
            Routing tensor of shape (B, pl, C_out) or (B, pl).
        """
        is_2d = x.dim() == 2
        if is_2d:
            x = x.unsqueeze(-1)
        x_norm = self.revin(x, mode="norm")
        B = x.shape[0]

        if self._forced_gate is not None:
            g = torch.full((B, self.pl, self.c_out), float(self._forced_gate), device=x.device)
        elif self.use_router and self.router is not None:
            g = self.router(x_norm)
            if g.dim() == 2 and self.c_out == 1:
                g = g.unsqueeze(-1)
        else:
            g = torch.full((B, self.pl, self.c_out), self.fixed_g, device=x.device)

        if is_2d and self.c_out == 1:
            return g.squeeze(-1)
        return g


# Backward-compatibility class alias
Decomp_TCWavKAN_Master = PSOTCWavKAN
