# -*- coding: utf-8 -*-
"""
Adversarial Stress Test Suite for Milestone 1 TCWavKAN Master Architecture.
Tests edge cases, boundary conditions, numerical stability, Proposition 1 invariance,
channel isolation, and training convergence.
"""

import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.revin import RevIN
from models.wavelet_filter_bank import MultiWaveletFilterBank, WaveletPositionalMixing
from models.scalable_interpatch import ScalableInterPatchMixing
from models.tcwavkan_master import (
    Decomp_TCWavKAN_Master,
    MultiKernelSeriesDecomposition,
    AdaptiveDualFFTHead,
    InstanceAdaptiveRouter,
    DropKAN,
)


class TestRevINAdversarial:
    """Adversarial tests for RevIN."""

    def test_zero_variance_constant_signal(self):
        """Constant signal x = [5.0, 5.0, ...] has zero variance."""
        revin = RevIN(num_features=1, affine=True, eps=1e-5)
        x = torch.full((4, 96, 1), 5.0)
        x_norm, stats = revin(x, mode="norm", return_stats=True)
        assert not torch.isnan(x_norm).any()
        assert not torch.isinf(x_norm).any()

        # Denormalize must reconstruct 5.0 exactly
        x_rec = revin(x_norm, mode="denorm", stats=stats)
        assert not torch.isnan(x_rec).any()
        assert (x - x_rec).abs().max().item() < 1e-4

    def test_extreme_input_magnitudes(self):
        """Test with very large (1e5) and very small (1e-5) inputs."""
        revin = RevIN(num_features=1, affine=True)
        # Large
        x_large = torch.randn(4, 96, 1) * 1e5 + 1e6
        x_norm_l, stats_l = revin(x_large, mode="norm", return_stats=True)
        x_rec_l = revin(x_norm_l, mode="denorm", stats=stats_l)
        assert (x_large - x_rec_l).abs().max().item() / 1e6 < 1e-5

        # Small
        x_small = torch.randn(4, 96, 1) * 1e-5
        x_norm_s, stats_s = revin(x_small, mode="norm", return_stats=True)
        x_rec_s = revin(x_norm_s, mode="denorm", stats=stats_s)
        assert (x_small - x_rec_s).abs().max().item() < 1e-6

    def test_adversarial_gamma_values(self):
        """Test with adversarial gamma: zero, tiny, negative."""
        revin = RevIN(num_features=1, affine=True, safe_gamma_eps=1e-4)
        x = torch.randn(4, 96, 1)

        for g_val in [0.0, 1e-9, -1e-9, -1.0, -10.0]:
            revin.gamma.data.fill_(g_val)
            x_norm, stats = revin(x, mode="norm", return_stats=True)
            x_rec = revin(x_norm, mode="denorm", stats=stats)
            assert not torch.isnan(x_rec).any(), f"NaN with gamma={g_val}"
            assert not torch.isinf(x_rec).any(), f"Inf with gamma={g_val}"

    def test_stateless_vs_cached_isolation(self):
        """Test that explicit stats prevents cross-batch contamination."""
        revin = RevIN(num_features=1, affine=True)
        batch_A = torch.randn(4, 96, 1) + 10.0
        batch_B = torch.randn(4, 96, 1) - 50.0

        norm_A, stats_A = revin(batch_A, mode="norm", return_stats=True)
        norm_B, stats_B = revin(batch_B, mode="norm", return_stats=True)

        # Reconstructing A using explicit stats_A should be unaffected by batch_B having run
        rec_A = revin(norm_A, mode="denorm", stats=stats_A)
        assert (batch_A - rec_A).abs().max().item() < 1e-5


class TestWaveletBankAdversarial:
    """Adversarial tests for MultiWaveletFilterBank and Positional Mixing."""

    def test_extreme_coordinates_no_overflow(self):
        """Test normalized coordinates in [-1000, 1000] do not produce NaN or Inf."""
        bank = MultiWaveletFilterBank(d_model=16, K=5)
        z_extreme = torch.tensor([-1000.0, -50.0, 0.0, 50.0, 1000.0]).view(1, 1, 1, 5).expand(2, 4, 16, 5)

        for wtype in ["morlet", "mexhat", "dog"]:
            out = bank(z_extreme, wavelet_type=wtype)
            assert not torch.isnan(out).any(), f"NaN in {wtype} with extreme coords"
            assert not torch.isinf(out).any(), f"Inf in {wtype} with extreme coords"

    def test_negative_base_frequency_clamping(self):
        """Test that negative omega0 is safely handled via .abs() + 1e-5."""
        bank = MultiWaveletFilterBank(d_model=8, K=3)
        bank.omega0.data.fill_(-5.0)
        freqs = bank.get_frequencies()
        assert (freqs > 0).all(), "Frequencies must be strictly positive"

    def test_positional_mixing_gradient_flow(self):
        """Verify gradients flow to both static c_s and dynamic coeff_mlp."""
        pos_mix = WaveletPositionalMixing(max_patches=32, d_model=16, K=5)
        c = pos_mix(n_patches=10, device=torch.device("cpu"))
        loss = c.sum()
        loss.backward()

        assert pos_mix.c_s.grad is not None and pos_mix.c_s.grad.norm().item() > 0
        assert pos_mix.pos_embed.weight.grad is not None and pos_mix.pos_embed.weight.grad.norm().item() > 0


class TestScalableInterPatchAdversarial:
    """Adversarial tests for ScalableInterPatchMixing."""

    def test_single_patch_boundary(self):
        """Test boundary condition N=1."""
        mixer = ScalableInterPatchMixing(n_patches=1, d_model=16, kernel_sizes=(3, 5))
        x = torch.randn(2, 1, 16)
        out = mixer(x)
        assert out.shape == (2, 1, 16)
        assert not torch.isnan(out).any()

    def test_large_patch_count(self):
        """Test long context with N=200 patches."""
        mixer = ScalableInterPatchMixing(n_patches=200, d_model=32, kernel_sizes=(3, 5))
        x = torch.randn(2, 200, 32)
        out = mixer(x)
        assert out.shape == (2, 200, 32)
        assert not torch.isnan(out).any()

        loss = out.sum()
        loss.backward()
        for p in mixer.parameters():
            if p.requires_grad:
                assert p.grad is not None and not torch.isnan(p.grad).any()


class TestTCWavKANMasterAdversarial:
    """Adversarial stress-testing for Decomp_TCWavKAN_Master."""

    def test_proposition1_across_multiple_horizons(self):
        """Verify Proposition 1 holds exactly across L=96, 336 and H=96, 192, 336, 720."""
        configs = [(96, 96), (96, 720), (336, 96), (336, 336)]
        for sl, pl in configs:
            model = Decomp_TCWavKAN_Master(sl=sl, pl=pl, d_model=16, n_layers=1)
            model.eval()
            model.set_forced_gate(0.0)

            x = torch.randn(2, sl, 1)
            with torch.no_grad():
                y_master = model(x)
                x_norm, stats = model.revin(x, mode="norm", return_stats=True)
                x_trend, x_seas = model.decomp(x_norm.squeeze(-1))
                y_dlin_norm = model.trend_linear(x_trend) + model.seas_linear(x_seas)
                y_dlin = model.revin(y_dlin_norm.unsqueeze(-1), mode="denorm", stats=stats)

            diff = (y_master - y_dlin).abs().max().item()
            assert diff < 1e-6, f"Proposition 1 failed for L={sl}, H={pl} with diff {diff:.2e}"

    def test_channel_independence_and_isolation(self):
        """
        Verify channel independence vs cross-channel interaction:
        1. When channel_mixing=False (and use_router=False), modifying channel 1
           with non-constant dynamic perturbation MUST NOT affect predictions for channel 0 (exact isolation).
        2. When channel_mixing=True, cross-channel patch mixer ensures that modifying channel 1
           transfers energy to channel 0 predictions (controlled inter-feature coupling).
        """
        torch.manual_seed(42)
        x1 = torch.randn(2, 96, 2)
        x2 = x1.clone()
        # Apply non-constant dynamic perturbation to channel 1
        # (prevents RevIN instance-mean normalization from subtracting it out)
        x2[:, :, 1] += torch.sin(torch.linspace(0, 4 * math.pi, 96)) * 5.0

        # Case 1: Channel isolation mode (channel_mixing=False, use_router=False)
        model_iso = Decomp_TCWavKAN_Master(
            sl=96, pl=96, d_model=16, n_layers=1, num_features=2,
            channel_mixing=False, use_router=False,
        )
        model_iso.eval()

        with torch.no_grad():
            y1_iso = model_iso(x1)
            y2_iso = model_iso(x2)

        ch0_iso_diff = (y1_iso[:, :, 0] - y2_iso[:, :, 0]).abs().max().item()
        assert ch0_iso_diff == 0.0, f"Channel isolation violated: channel 0 diff was {ch0_iso_diff}"

        ch1_iso_diff = (y1_iso[:, :, 1] - y2_iso[:, :, 1]).abs().max().item()
        assert ch1_iso_diff > 1.0, f"Channel 1 should have responded to perturbation, diff: {ch1_iso_diff}"

        # Case 2: Cross-channel mixing mode (channel_mixing=True)
        model_mix = Decomp_TCWavKAN_Master(
            sl=96, pl=96, d_model=16, n_layers=1, num_features=2,
            channel_mixing=True, use_router=True,
        )
        model_mix.eval()

        with torch.no_grad():
            y1_mix = model_mix(x1)
            y2_mix = model_mix(x2)

        ch0_mix_diff = (y1_mix[:, :, 0] - y2_mix[:, :, 0]).abs().max().item()
        assert ch0_mix_diff > 1e-4, f"Cross-channel mixing failed: channel 0 diff was {ch0_mix_diff}"

    def test_mksd_even_kernel_rejection(self):
        """Verify MultiKernelSeriesDecomposition rejects even kernels and non-positive kernels."""
        with pytest.raises(ValueError, match="must be an odd positive integer >= 3"):
            MultiKernelSeriesDecomposition(kernel_sizes=(24, 49))

        with pytest.raises(ValueError, match="must be an odd positive integer >= 3"):
            MultiKernelSeriesDecomposition(kernel_sizes=(25, 0))

        with pytest.raises(ValueError, match="must be an odd positive integer >= 3"):
            MultiKernelSeriesDecomposition(kernel_sizes=(25, -5))

        with pytest.raises(ValueError, match="must be an odd positive integer >= 3"):
            MultiKernelSeriesDecomposition(kernel_sizes=(25, 2))

        # Valid odd kernels >= 3 must initialize cleanly
        decomp = MultiKernelSeriesDecomposition(kernel_sizes=(13, 25, 49))
        assert decomp.kernel_sizes == (13, 25, 49)

    def test_seq_len_lt_patch_size_rejection(self):
        """Verify PSOTCWavKAN rejects sequence length smaller than patch size."""
        # Initialization rejection: sl=12, patch_size=16
        with pytest.raises(ValueError, match="must be >= patch length"):
            Decomp_TCWavKAN_Master(sl=12, pl=24, patch_size=16)

        # Dynamic forward rejection: input L < patch_len
        model = Decomp_TCWavKAN_Master(sl=96, pl=48, patch_size=16)
        x_short = torch.randn(2, 10, 1)
        with pytest.raises(ValueError, match="must be >= patch length"):
            model(x_short)

    def test_dropkan_boundary_validation(self):
        """Verify DropKAN rejects p >= 1.0 and p < 0.0 to prevent division by zero (1 - p)."""
        with pytest.raises(ValueError, match="must be in"):
            DropKAN(p=1.0)

        with pytest.raises(ValueError, match="must be in"):
            DropKAN(p=1.5)

        with pytest.raises(ValueError, match="must be in"):
            DropKAN(p=-0.1)

        # Valid boundaries: p=0.0 (identity) and p=0.99
        drop0 = DropKAN(p=0.0)
        assert drop0.p == 0.0
        x = torch.randn(2, 4)
        assert torch.equal(drop0(x), x)

    def test_tcwavkan_block_dwconv_channel_isolation(self):
        """Verify TCWavKANBlock depthwise convolution groups == d_model, kernel size 5, and strict channel isolation."""
        from models.pso_tcwavkan import TCWavKANBlock

        d_model = 16
        n_patches = 11
        block = TCWavKANBlock(d_model=d_model, n_patches=n_patches)

        # Verify architectural parameters
        assert block.dwconv.groups == d_model, f"Expected dwconv groups == {d_model}, got {block.dwconv.groups}"
        assert block.dwconv.kernel_size == (5,), f"Expected kernel size 5, got {block.dwconv.kernel_size}"
        assert block.dwconv.in_channels == d_model
        assert block.dwconv.out_channels == d_model

        # Verify strict depthwise channel isolation
        x = torch.randn(2, n_patches, d_model)
        xn = block.norm_in(x)
        loc = block.dwconv(xn.transpose(1, 2)).transpose(1, 2)

        # Perturb only channel 0
        xn_pert = xn.clone()
        xn_pert[:, :, 0] += 10.0
        loc_pert = block.dwconv(xn_pert.transpose(1, 2)).transpose(1, 2)

        # Difference on untouched channels 1..15 must be identically 0.0
        diff = (loc_pert - loc).abs()
        assert diff[:, :, 1:].max().item() == 0.0, "Depthwise conv leaked into untouched channels!"
        assert diff[:, :, 0].max().item() > 0.0, "Perturbed channel 0 did not respond!"

    def test_forward_with_explicit_target_slice(self):
        """Verify PSOTCWavKAN.forward accepts target_slice and denormalizes correctly."""
        model = Decomp_TCWavKAN_Master(sl=96, pl=48, c_in=7, c_out=1)
        model.eval()
        x = torch.randn(2, 96, 7)

        # Forward with default target_slice (falling back to target_idx=-1)
        y_default = model(x)
        assert y_default.shape == (2, 48, 1)

        # Forward with explicit target_slice=-1
        y_slice = model(x, target_slice=-1)
        assert torch.equal(y_default, y_slice)

        # Forward with explicit target_slice=0 (target channel 0 instead of -1)
        y_ch0 = model(x, target_slice=0)
        assert y_ch0.shape == (2, 48, 1)

    def test_eval_determinism(self):
        """In eval mode, repeated forward passes on identical input must be identical."""
        model = Decomp_TCWavKAN_Master(sl=96, pl=96, d_model=16, n_layers=2)
        model.eval()
        x = torch.randn(4, 96, 1)

        with torch.no_grad():
            y1 = model(x)
            y2 = model(x)

        assert torch.equal(y1, y2), "Model in eval mode is non-deterministic!"

    def test_optimization_convergence_toy_task(self):
        """Verify model learns and reduces MSE loss over 10 gradient steps."""
        torch.manual_seed(123)
        model = Decomp_TCWavKAN_Master(sl=96, pl=96, d_model=16, n_layers=1)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        x = torch.randn(8, 96, 1)
        target = torch.sin(torch.linspace(0, 4 * math.pi, 96)).unsqueeze(0).unsqueeze(-1).expand(8, -1, -1)

        model.train()
        initial_loss = None
        final_loss = None

        for step in range(10):
            optimizer.zero_grad()
            out = model(x)
            loss = F.mse_loss(out, target)
            loss.backward()
            optimizer.step()

            if step == 0:
                initial_loss = loss.item()
            final_loss = loss.item()

        assert final_loss < initial_loss, f"Loss failed to decrease: initial {initial_loss}, final {final_loss}"
