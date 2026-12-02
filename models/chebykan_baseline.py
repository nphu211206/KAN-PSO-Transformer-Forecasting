"""
ChebyKAN Baseline — ablation model for WD-KAN paper.
Source: SynodicMonth/ChebyKAN (ChebyKANLayer.py, read 2026-10-01)

Used in Table 2 (Ablation Study):
  B-spline KAN (efficient-kan) vs ChebyKAN vs WaveletKAN vs WD-KAN

Chebyshev KAN properties:
  • No grid, no matrix inversion → fully differentiable
  • Chebyshev T_n(x) = 2x·T_{n-1}(x) - T_{n-2}(x), x=tanh(input)
  • Faster than B-spline, but no time-frequency localization
  • Weak for non-stationary data (no compact support like wavelet)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChebyKANLayer(nn.Module):
    """Chebyshev Polynomial KAN layer.

    cheby_coeffs: (input_dim, output_dim, degree+1)
    Uses tanh to map input to [-1, 1] before computing Chebyshev basis.
    """

    def __init__(self, input_dim: int, output_dim: int, degree: int = 4):
        super().__init__()
        self.input_dim  = input_dim
        self.output_dim = output_dim
        self.degree     = degree

        self.cheby_coeffs = nn.Parameter(
            torch.empty(input_dim, output_dim, degree + 1)
        )
        nn.init.normal_(
            self.cheby_coeffs, mean=0.0,
            std=1.0 / (input_dim * (degree + 1))
        )
        self.bn = nn.BatchNorm1d(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, input_dim) → (batch, output_dim)"""
        x = torch.tanh(x)  # map to [-1, 1]

        # Chebyshev recurrence T_n(x)
        cheby = [torch.ones_like(x), x]
        for n in range(2, self.degree + 1):
            cheby.append(2.0 * x * cheby[-1] - cheby[-2])
        cheby = torch.stack(cheby, dim=-1)  # (B, input_dim, degree+1)

        # Sum over degree: (B, in, d+1) × (in, out, d+1) → (B, out)
        out = torch.einsum("bid,iod->bo", cheby, self.cheby_coeffs)
        return self.bn(out)


class ChebyKAN_TS(nn.Module):
    """ChebyKAN time-series model — ablation baseline for WD-KAN paper.

    Minimal architecture: flatten input → ChebyKAN layers → output.
    No decomposition, no RevIN → shows their contribution when ablated.
    """

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        n_features: int = 1,
        target_dim: int = 1,
        degree: int = 4,
        hidden_dim: int = 0,
    ):
        super().__init__()
        flat_dim = seq_len * n_features
        out_dim  = pred_len * target_dim

        if hidden_dim > 0:
            self.net = nn.Sequential(
                ChebyKANLayer(flat_dim, hidden_dim, degree),
                nn.SiLU(),
                ChebyKANLayer(hidden_dim, out_dim, degree),
            )
        else:
            self.net = ChebyKANLayer(flat_dim, out_dim, degree)

        self.pred_len   = pred_len
        self.target_dim = target_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, C) → (B, H, target_dim)"""
        B = x.size(0)
        out = self.net(x.reshape(B, -1))
        return out.reshape(B, self.pred_len, self.target_dim)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChebyKAN_TS(seq_len=96, pred_len=96, n_features=1, target_dim=1, degree=4)
    model.to(device)
    x = torch.randn(16, 96, 1, device=device)
    y = model(x)
    assert y.shape == (16, 96, 1), f"Shape error: {y.shape}"
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"ChebyKAN_TS: {tuple(x.shape)} → {tuple(y.shape)},  params={params:,}  ✓")
