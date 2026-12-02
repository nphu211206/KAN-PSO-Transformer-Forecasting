"""
WD-KAN v4: Final Master Version
================================
Built directly FROM source code of:
  1. TimeMixer (ICLR 2024):   DFT_series_decomp + MultiScaleSeasonMixing + MultiScaleTrendMixing
     Source: external/TimeMixer/models/TimeMixer.py (lines 8-183, read 2026-10-01)
  2. PatchTST (ICLR 2023):    exact patching (ReplicationPad1d + unfold)
     Source: external/PatchTST/PatchTST_supervised/layers/PatchTST_backbone.py (lines 36-70)
  3. TimeMixer StandardNorm:   Normalize class (exact copy with attribution)
     Source: external/TimeMixer/layers/StandardNorm.py (lines 1-68, read 2026-10-01)
  4. Wav-KAN:                  WaveletKAN edge activation
     Source: external/Wav-KAN/KAN.py (read 2026-10-01)

WD-KAN novelty = replace TSTiEncoder (Transformer attention) with WaveletKAN edges.
This gives: time-frequency localization instead of global attention.

Architecture:
    X (B, L, 1)
    ↓ [Normalize — from TimeMixer StandardNorm.py]
    ↓ [DFT_series_decomp — from TimeMixer, top-k=5]
    │ produces season_list and trend_list at multiple scales
    ↓ [MultiScaleSeasonMixing — from TimeMixer, bottom-up]
    ↓ [MultiScaleTrendMixing — from TimeMixer, top-down]
    ↓ [PatchTST patching — ReplicationPad1d + unfold]
    ↓ [WaveletKAN — replaces Transformer, our contribution]
    ↓ [Linear head — from PatchTST Flatten_Head]
    ↓ [Normalize denorm]
    Y (B, H, 1)
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


# ─────────────────────────────────────────────────────────────────────────────
# FROM: external/TimeMixer/layers/StandardNorm.py (exact copy, MIT license)
# ─────────────────────────────────────────────────────────────────────────────

class Normalize(nn.Module):
    """
    Exact copy from TimeMixer/layers/StandardNorm.py.
    Supports both mean-subtraction (RevIN style) and subtract_last.
    """
    def __init__(self, num_features: int, eps=1e-5, affine=False,
                 subtract_last=False, non_norm=False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        self.non_norm = non_norm
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(self.num_features))
            self.affine_bias   = nn.Parameter(torch.zeros(self.num_features))

    def forward(self, x, mode: str):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        return x

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(
            torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps
        ).detach()

    def _normalize(self, x):
        if self.non_norm: return x
        x = x - (self.last if self.subtract_last else self.mean)
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.non_norm: return x
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps**2)
        x = x * self.stdev
        x = x + (self.last if self.subtract_last else self.mean)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# FROM: external/TimeMixer/models/TimeMixer.py (lines 8-25, exact copy)
# ─────────────────────────────────────────────────────────────────────────────

class DFT_series_decomp(nn.Module):
    """
    DFT-based series decomposition — exact copy from TimeMixer.py lines 8-25.
    Keeps top-k frequency components as seasonal, rest as trend.
    Superior to moving-average: handles multiple seasonal periods simultaneously.
    """
    def __init__(self, top_k=5):
        super().__init__()
        self.top_k = top_k

    def forward(self, x):
        xf = torch.fft.rfft(x)
        freq = abs(xf)
        freq[0] = 0  # zero DC component (mean)
        top_k_freq, top_list = torch.topk(freq, self.top_k)
        xf[freq <= top_k_freq.min()] = 0
        x_season = torch.fft.irfft(xf, n=x.size(-1))
        x_trend = x - x_season
        return x_season, x_trend


# ─────────────────────────────────────────────────────────────────────────────
# FROM: external/TimeMixer/models/TimeMixer.py (lines 28-114, adapted)
# MultiScaleSeasonMixing: bottom-up mixing
# MultiScaleTrendMixing: top-down mixing
# Adapted: configs object → explicit parameters for simpler integration
# ─────────────────────────────────────────────────────────────────────────────

class MultiScaleSeasonMixing(nn.Module):
    """
    Bottom-up season mixing — from TimeMixer.py lines 28-69.
    Propagates fine-scale seasonal patterns to coarser scales.
    """
    def __init__(self, seq_len: int, down_sampling_window: int = 2,
                 down_sampling_layers: int = 3):
        super().__init__()
        self.down_sampling_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(
                    seq_len // (down_sampling_window ** i),
                    seq_len // (down_sampling_window ** (i + 1)),
                ),
                nn.GELU(),
                nn.Linear(
                    seq_len // (down_sampling_window ** (i + 1)),
                    seq_len // (down_sampling_window ** (i + 1)),
                ),
            )
            for i in range(down_sampling_layers)
        ])

    def forward(self, season_list):
        out_high = season_list[0]
        out_low  = season_list[1]
        out_season_list = [out_high.permute(0, 2, 1)]

        for i in range(len(season_list) - 1):
            out_low_res = self.down_sampling_layers[i](out_high)
            out_low     = out_low + out_low_res
            out_high    = out_low
            if i + 2 <= len(season_list) - 1:
                out_low = season_list[i + 2]
            out_season_list.append(out_high.permute(0, 2, 1))

        return out_season_list


class MultiScaleTrendMixing(nn.Module):
    """
    Top-down trend mixing — from TimeMixer.py lines 72-114.
    Propagates coarse-scale trend to finer scales.
    """
    def __init__(self, seq_len: int, down_sampling_window: int = 2,
                 down_sampling_layers: int = 3):
        super().__init__()
        self.up_sampling_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(
                    seq_len // (down_sampling_window ** (i + 1)),
                    seq_len // (down_sampling_window ** i),
                ),
                nn.GELU(),
                nn.Linear(
                    seq_len // (down_sampling_window ** i),
                    seq_len // (down_sampling_window ** i),
                ),
            )
            for i in reversed(range(down_sampling_layers))
        ])

    def forward(self, trend_list):
        trend_list_reverse = trend_list.copy()
        trend_list_reverse.reverse()
        out_low  = trend_list_reverse[0]
        out_high = trend_list_reverse[1]
        out_trend_list = [out_low.permute(0, 2, 1)]

        for i in range(len(trend_list_reverse) - 1):
            out_high_res = self.up_sampling_layers[i](out_low)
            out_high     = out_high + out_high_res
            out_low      = out_high
            if i + 2 <= len(trend_list_reverse) - 1:
                out_high = trend_list_reverse[i + 2]
            out_trend_list.append(out_low.permute(0, 2, 1))

        out_trend_list.reverse()
        return out_trend_list


# ─────────────────────────────────────────────────────────────────────────────
# WaveletKAN — our contribution (K=5 atoms/edge, no B-spline grid)
# Source: external/Wav-KAN/KAN.py (activation logic) + FourierKAN smooth init
# ─────────────────────────────────────────────────────────────────────────────

def _mexican_hat(z): return (1. - z**2) * torch.exp(-0.5 * z**2)
def _morlet(z, w=6.): return torch.exp(-0.5 * z**2) * torch.cos(w * z)
def _dog(z): return -z * torch.exp(-0.5 * z**2)
_WFNS = {"mexican_hat": _mexican_hat, "morlet": _morlet, "dog": _dog}


class _SafeBN(nn.Module):
    def __init__(self, n): super().__init__(); self.bn = nn.BatchNorm1d(n)
    def forward(self, x): return x if (self.training and x.size(0) == 1) else self.bn(x)


class WaveletKANLinear(nn.Module):
    """
    Wavelet KAN edge layer — K=5 atoms/edge.
    Activation: w_b·SiLU(x) + w_s·Σ_k c_k·ψ((x-μ_k)/σ_k)

    Key advantages over B-spline KAN:
    - No grid update → Adam moments never corrupted
    - No lstsq → no numerical instability
    - Wavelet basis → time-frequency localization

    Source: logic from external/Wav-KAN/KAN.py
    Init: smooth initialization from GistNoesis/FourierKAN
    """
    def __init__(self, in_f: int, out_f: int, K: int = 5,
                 wtype: str = "morlet", use_bn: bool = True):
        super().__init__()
        self.in_f = in_f; self.K = K
        self.wfn  = _WFNS[wtype]
        self.bw   = nn.Parameter(torch.empty(out_f, in_f))
        self.act  = nn.SiLU()
        self.mu   = nn.Parameter(torch.empty(in_f, out_f, K))
        self.ls   = nn.Parameter(torch.empty(in_f, out_f, K))
        self.c    = nn.Parameter(torch.empty(in_f, out_f, K))
        self.sb   = nn.Parameter(torch.tensor(1.))
        self.sw   = nn.Parameter(torch.tensor(1.))
        self.bn   = _SafeBN(out_f) if use_bn else nn.Identity()
        self._init()

    def _init(self):
        nn.init.kaiming_uniform_(self.bw, a=math.sqrt(5))
        with torch.no_grad():
            self.mu.data.copy_(
                torch.linspace(-2., 2., self.K).view(1, 1, -1).expand_as(self.mu)
            )
            self.ls.data.zero_()
            std = 1. / math.sqrt(self.in_f * self.K)
            self.c.data.normal_(0, std)
            # Attenuate higher-order atoms (FourierKAN smooth init)
            self.c.data *= (1. / torch.arange(1, self.K + 1).float()).view(1, 1, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, in_f) → (B, out_f)"""
        base = F.linear(self.act(x), self.bw)
        xe   = x.unsqueeze(-1).unsqueeze(-1)
        sig  = (F.softplus(self.ls) + 1e-4).unsqueeze(0)
        z    = (xe - self.mu.unsqueeze(0)) / sig
        wav  = (self.c.unsqueeze(0) * self.wfn(z)).sum(-1).sum(1)
        return self.bn(self.sb * base + self.sw * wav)


# ─────────────────────────────────────────────────────────────────────────────
# WD-KAN v4: Full Integration
# ─────────────────────────────────────────────────────────────────────────────

class WD_KAN_v4(nn.Module):
    """
    WD-KAN v4: TimeMixer decomp + PatchTST patching + WaveletKAN

    What each component does:
      Normalize        → from TimeMixer StandardNorm.py   (exact code)
      DFT_series_decomp→ from TimeMixer TimeMixer.py L8-25 (exact code)
      MultiScaleMixing → from TimeMixer TimeMixer.py L28-114 (exact code)
      Patching         → from PatchTST backbone.py L36-70  (exact code)
      WaveletKAN       → our contribution (replaces Transformer)

    Novelty claim: same decomposition framework as TimeMixer (ICLR 2024),
    same patching as PatchTST (ICLR 2023), but replace expensive Transformer
    attention O(n²) with wavelet KAN O(n·K) — faster and time-freq localized.
    """

    def __init__(
        self,
        seq_len:              int   = 96,
        pred_len:             int   = 96,
        # TimeMixer params
        down_sampling_window: int   = 2,
        down_sampling_layers: int   = 3,
        top_k:                int   = 5,
        # PatchTST params
        patch_len:            int   = 16,
        patch_stride:         int   = 8,
        # WaveletKAN params
        K:                    int   = 5,
        wavelet_type:         str   = "morlet",
        use_bn:               bool  = True,
        dropout:              float = 0.1,
        # Norm params
        subtract_last:        bool  = False,
        affine_norm:          bool  = True,
    ):
        super().__init__()
        self.seq_len  = seq_len
        self.pred_len = pred_len
        self.dsw      = down_sampling_window
        self.dsl      = down_sampling_layers

        # 1. Normalize (from TimeMixer)
        self.norm = Normalize(1, affine=affine_norm, subtract_last=subtract_last)

        # 2. Multi-scale downsampling inputs
        # TimeMixer creates x_list by avg-pooling original at scales 2^0, 2^1, ..., 2^dsl
        self.down_pool = nn.ModuleList([
            nn.AvgPool1d(kernel_size=down_sampling_window ** i,
                         stride=down_sampling_window ** i, padding=0)
            for i in range(1, down_sampling_layers + 1)
        ])

        # 3. DFT decomp (from TimeMixer)
        self.dft_decomp = DFT_series_decomp(top_k=top_k)

        # 4. Multi-scale mixing (from TimeMixer)
        self.season_mix = MultiScaleSeasonMixing(
            seq_len, down_sampling_window, down_sampling_layers)
        self.trend_mix  = MultiScaleTrendMixing(
            seq_len, down_sampling_window, down_sampling_layers)

        # 5. Patching (from PatchTST backbone.py lines 36-70)
        # patch_num = floor((L - P) / S) + 1 + 1 (with end padding)
        self.patch_pad  = nn.ReplicationPad1d((0, patch_stride))  # exact from PatchTST
        patch_num       = (seq_len - patch_len) // patch_stride + 1 + 1
        kan_in          = patch_num * patch_len

        # 6. WaveletKAN head (replaces Transformer in PatchTST)
        self.kan    = WaveletKANLinear(kan_in, pred_len, K=K,
                                       wtype=wavelet_type, use_bn=use_bn)
        self.drop   = nn.Dropout(dropout)

        # 7. Predict layers for each scale (from TimeMixer)
        self.predict_layers = nn.ModuleList([
            nn.Linear(seq_len // (down_sampling_window ** i), pred_len)
            for i in range(down_sampling_layers + 1)
        ])

        self._patch_len = patch_len
        self._patch_str = patch_stride
        self._kan_in    = kan_in

    def _make_x_list(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Downsample x at multiple scales — exactly as TimeMixer does."""
        # x: (B, L, 1) → permute for pool → (B, 1, L)
        x_p = x.permute(0, 2, 1)
        x_list = [x]  # scale 0: original
        for pool in self.down_pool:
            x_down = pool(x_p).permute(0, 2, 1)  # (B, L//2^i, 1)
            x_list.append(x_down)
        return x_list

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, 1) → (B, H, 1)"""
        B = x.size(0)

        # 1. Normalize (TimeMixer Normalize.forward with mode='norm')
        x = self.norm(x, 'norm')

        # 2. Build multi-scale x_list
        x_list = self._make_x_list(x)  # [(B,L,1), (B,L/2,1), (B,L/4,1), ...]

        # 3. DFT decompose each scale
        season_list, trend_list = [], []
        for xi in x_list:
            # DFT_series_decomp operates on last dim → need (B, C, T) format
            xi_t = xi.squeeze(-1)                    # (B, T)
            s, t = self.dft_decomp(xi_t)
            season_list.append(s.unsqueeze(-1).permute(0, 2, 1))  # (B, 1, T)
            trend_list.append(t.unsqueeze(-1).permute(0, 2, 1))   # (B, 1, T)

        # 4. Multi-scale mixing (TimeMixer bottom-up season, top-down trend)
        out_season_list = self.season_mix(season_list)  # list of (B, T_i, 1)
        out_trend_list  = self.trend_mix(trend_list)    # list of (B, T_i, 1)

        # 5. Scale-wise linear predictions (TimeMixer predict_layers)
        dec_out = 0
        for i, (os, ot, pred_layer) in enumerate(
            zip(out_season_list, out_trend_list, self.predict_layers)
        ):
            mixed = (os + ot).squeeze(-1)             # (B, T_i)
            dec_out = dec_out + pred_layer(mixed)     # (B, H)

        # 6. Fine-scale patching + WaveletKAN (PatchTST patching + our KAN head)
        x_fine = x.squeeze(-1)                        # (B, L)
        # PatchTST exact patching: ReplicationPad1d + unfold (lines 37, 70)
        x_pad    = self.patch_pad(x_fine.unsqueeze(1)).squeeze(1)  # (B, L+S)
        patches  = x_pad.unfold(-1, self._patch_len, self._patch_str)  # (B, n_p, P)
        s_flat   = patches.reshape(B, -1)              # (B, n_p * P)

        if s_flat.size(1) > self._kan_in:
            s_flat = s_flat[:, :self._kan_in]
        elif s_flat.size(1) < self._kan_in:
            s_flat = F.pad(s_flat, (0, self._kan_in - s_flat.size(1)))

        kan_out = self.drop(self.kan(s_flat))          # (B, H)

        # 7. Combine: linear predictions + WaveletKAN residual
        out = (dec_out + kan_out).unsqueeze(-1)        # (B, H, 1)

        # 8. Denormalize (TimeMixer Normalize.forward with mode='denorm')
        return self.norm(out, 'denorm')

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# Sanity check
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import time
    print("=" * 65)
    print("WD-KAN v4 Sanity Check")
    print("(TimeMixer decomp + PatchTST patching + WaveletKAN)")
    print("=" * 65)

    for seq_len, pred_len in [(96, 96), (336, 96), (96, 192)]:
        model = WD_KAN_v4(seq_len=seq_len, pred_len=pred_len, wavelet_type="morlet")
        x = torch.randn(32, seq_len, 1)
        y = model(x)
        assert y.shape == (32, pred_len, 1), f"Shape: {y.shape}"
        print(f"  L={seq_len} H={pred_len}: {tuple(x.shape)} → {tuple(y.shape)}"
              f"  params={model.n_params():,}")

    # Gradient flow
    model = WD_KAN_v4(seq_len=96, pred_len=96)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(5):
        opt.zero_grad()
        F.mse_loss(model(torch.randn(32, 96, 1)), torch.randn(32, 96, 1)).backward()
        opt.step()
        losses.append(F.mse_loss(model(torch.randn(16, 96, 1)),
                                  torch.randn(16, 96, 1)).item())
    print(f"\n  5-step eval losses: {[f'{l:.4f}' for l in losses]}")
    print("\n  ALL OK - WD-KAN v4 ready")
    print("\n  Attribution:")
    print("  - DFT_series_decomp:        TimeMixer/models/TimeMixer.py L8-25")
    print("  - MultiScaleSeason/TrendMix: TimeMixer/models/TimeMixer.py L28-114")
    print("  - Normalize:                TimeMixer/layers/StandardNorm.py")
    print("  - Patching:                 PatchTST/layers/PatchTST_backbone.py L36-70")
    print("  - WaveletKAN edges:         Wav-KAN/KAN.py (K=5, our contribution)")
