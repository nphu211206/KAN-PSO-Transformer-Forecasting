# -*- coding: utf-8 -*-
"""
models/physics_loss.py — IEEE Std C57.91-2011 & IEC 60076-7 Transformer Thermal Physics Module.

Implements:
1. IEEE C57.91-2011 / IEC 60076-7 thermal differential equations and loss-loss ratio thermal inertia.
2. Exact calculation of per-unit electrical load ratio K from 6 ETT electrical covariates.
3. Winding hot-spot temperature (HST) calculation: Theta_HST = Theta_OT + DeltaTheta_H,R * K^y.
4. Arrhenius Relative Aging Acceleration Factor V (E_A / R = 15,000 K, T_ref = 110 C).
5. Montsinger empirical doubling law (V = 2^((Theta_H - 98)/6)) for comparative ablation.
6. Scale-invariant discrete physics regularization loss for PyTorch batch optimization.
7. Downstream Dynamic Thermal Rating (DTR) alert precision, recall, F1, and aging error metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class IEEE_C57_91_Constants:
    """Standardized physical constants from IEEE Std C57.91-2011 and IEC 60076-7."""
    TAU_O_DEFAULT: float = 2.0             # Oil thermal time constant (hours, typical 1.5 - 3.5 h)
    DELTA_THETA_OR_DEFAULT: float = 55.0    # Rated top-oil rise over ambient (deg C, 65 C rise unit)
    DELTA_THETA_HR_DEFAULT: float = 28.0    # Rated winding hot-spot rise over top-oil (deg C)
    LOSS_RATIO_R_DEFAULT: float = 3.5      # Ratio of load to no-load losses (typical 3.0 - 5.0)
    OIL_EXPONENT_X_DEFAULT: float = 0.8    # Non-linear oil convection exponent (0.8 for ONAN)
    WINDING_EXPONENT_Y_DEFAULT: float = 1.6  # Winding eddy/loss exponent (1.6 for ONAN, 2m)
    ARRHENIUS_B_DEFAULT: float = 15000.0   # Activation energy ratio E_A / R (Kelvin, standardized)
    T_REF_DEFAULT: float = 110.0           # Reference hot-spot temperature (deg C, 383.15 K)
    AMBIENT_TEMP_DEFAULT: float = 20.0     # Reference ambient air temperature (deg C)


def compute_load_ratio(
    load_covariates: torch.Tensor,
    rated_load: Optional[float] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Computes per-unit load ratio K from electrical load covariates.
    Supports either 6 ETT load features (HUFL, HULL, MUFL, MULL, LUFL, LULL) or pre-aggregated load.

    Parameters
    ----------
    load_covariates : torch.Tensor
        Tensor of shape (B, L, 6) or (B, L, C) or (B, L).
    rated_load : Optional[float]
        Rated apparent load S_rated (e.g. 99th percentile of training data).
        If None, normalizes by the 99th percentile across the input batch.
    eps : float
        Numerical stability floor.

    Returns
    -------
    k : torch.Tensor
        Per-unit load ratio tensor of shape (B, L) with K >= 0.
    """
    if load_covariates.ndim == 2:
        s_comp = torch.abs(load_covariates)
    elif load_covariates.ndim == 3:
        if load_covariates.shape[-1] >= 6:
            # Quadrature sum over 6 electrical load features: HUFL..LULL
            s_comp = torch.sqrt(torch.sum(load_covariates[:, :, :6] ** 2, dim=-1) + eps)
        else:
            s_comp = torch.sqrt(torch.sum(load_covariates ** 2, dim=-1) + eps)
    else:
        raise ValueError(f"Unsupported load_covariates shape: {load_covariates.shape}")

    if rated_load is None or rated_load <= 0.0:
        rated_load = float(torch.quantile(s_comp.detach(), 0.99).item())
        if rated_load <= eps:
            rated_load = 1.0

    k = torch.clamp(s_comp / (rated_load + eps), min=0.0)
    return k


def calculate_hotspot_temperature(
    top_oil_temp: torch.Tensor,
    load_ratio: torch.Tensor,
    delta_theta_hr: float = IEEE_C57_91_Constants.DELTA_THETA_HR_DEFAULT,
    y: float = IEEE_C57_91_Constants.WINDING_EXPONENT_Y_DEFAULT,
) -> torch.Tensor:
    """
    Computes winding Hot-Spot Temperature (HST) from bulk Top-Oil Temperature (OT) and load ratio.
    Theta_HST = Theta_OT + DeltaTheta_H,R * K^y.

    Parameters
    ----------
    top_oil_temp : torch.Tensor
        Top-oil temperature in deg C (B, H) or (B, H, 1).
    load_ratio : torch.Tensor
        Per-unit load ratio K (B, H) or (B, H, 1).
    delta_theta_hr : float
        Rated hot-spot rise over top-oil in deg C (nominal 28.0 C).
    y : float
        Winding loss exponent (nominal 1.6).

    Returns
    -------
    theta_hst : torch.Tensor
        Hot-spot temperature in deg C matching top_oil_temp shape.
    """
    k_pos = torch.clamp(load_ratio, min=0.0)
    delta_h = delta_theta_hr * (k_pos ** y)
    return top_oil_temp + delta_h


def calculate_relative_aging_rate(
    hotspot_temp: torch.Tensor,
    b_const: float = IEEE_C57_91_Constants.ARRHENIUS_B_DEFAULT,
    t_ref: float = IEEE_C57_91_Constants.T_REF_DEFAULT,
    max_exponent: float = 50.0,
) -> torch.Tensor:
    """
    Computes Arrhenius Relative Aging Acceleration Factor V (F_AA) under IEEE Std C57.91-2011.
    V = exp(B / (T_ref + 273.15) - B / (Theta_HST + 273.15)).

    Parameters
    ----------
    hotspot_temp : torch.Tensor
        Winding hot-spot temperature in deg C.
    b_const : float
        Activation energy constant E_A / R = 15,000 K.
    t_ref : float
        Reference temperature in deg C = 110.0 C (383.15 K).
    max_exponent : float
        Safety clamp on exp argument to prevent float32 overflow.

    Returns
    -------
    v : torch.Tensor
        Relative aging factor V (V=1.0 at 110 C).
    """
    t_abs = torch.clamp(hotspot_temp + 273.15, min=200.0)  # Clamped to > -73 C
    t_ref_abs = t_ref + 273.15
    exponent = (b_const / t_ref_abs) - (b_const / t_abs)
    exponent_clamped = torch.clamp(exponent, min=-max_exponent, max=max_exponent)
    return torch.exp(exponent_clamped)


def calculate_montsinger_aging_rate(hotspot_temp: torch.Tensor) -> torch.Tensor:
    """
    Computes legacy Montsinger 1930 empirical 6-degree doubling aging factor:
    V = 2^((Theta_HST - 98.0) / 6.0).
    Provided for comparative baseline and Figure 1 alignment.
    """
    power = torch.clamp((hotspot_temp - 98.0) / 6.0, min=-20.0, max=20.0)
    return 2.0 ** power


class ThermalInertiaLoss(nn.Module):
    """
    Physics-informed thermal inertia regularization loss for power transformers.
    Enforces the first-order ODE:
        dTheta_OT / dt = (1 / tau_o) * (DeltaTheta_o,U - (Theta_OT - Theta_A))
    where:
        DeltaTheta_o,U = DeltaTheta_o,R * ((K^2 * R + 1) / (R + 1))^x
    """

    def __init__(
        self,
        tau_o: float = IEEE_C57_91_Constants.TAU_O_DEFAULT,
        delta_theta_or: float = IEEE_C57_91_Constants.DELTA_THETA_OR_DEFAULT,
        r: float = IEEE_C57_91_Constants.LOSS_RATIO_R_DEFAULT,
        x: float = IEEE_C57_91_Constants.OIL_EXPONENT_X_DEFAULT,
        dt: float = 1.0,
        theta_a: float = IEEE_C57_91_Constants.AMBIENT_TEMP_DEFAULT,
    ) -> None:
        super().__init__()
        self.tau_o = float(tau_o)
        self.delta_theta_or = float(delta_theta_or)
        self.r = float(r)
        self.x = float(x)
        self.dt = float(dt)
        self.theta_a = float(theta_a)

    def forward(
        self,
        pred_ot: torch.Tensor,
        load_ratio: torch.Tensor,
        prev_ot: Optional[torch.Tensor] = None,
        mu_ot: float = 0.0,
        sigma_ot: float = 1.0,
        ambient_temp: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Computes scale-invariant physics loss.

        Parameters
        ----------
        pred_ot : torch.Tensor
            Forecasted top-oil temperature (B, H) or (B, H, 1) in normalized scale.
        load_ratio : torch.Tensor
            Per-unit load ratio K (B, H) or (B, H, 1).
        prev_ot : Optional[torch.Tensor]
            Historical top-oil observation at step t=0 (B, 1) from lookback.
        mu_ot, sigma_ot : float
            Mean and std dev of OT for physical un-normalization.
        ambient_temp : Optional[torch.Tensor]
            Ambient air temperature in deg C. If None, uses self.theta_a (20.0 C).

        Returns
        -------
        loss : torch.Tensor
            Scalar physics regularization loss.
        """
        p_ot = pred_ot.squeeze(-1) if pred_ot.ndim == 3 else pred_ot
        k = load_ratio.squeeze(-1) if load_ratio.ndim == 3 else load_ratio

        # Step 1: Un-normalize to physical degrees Celsius
        p_ot_c = p_ot * sigma_ot + mu_ot

        # Step 2: Temporal derivative approximation
        if prev_ot is not None:
            prev_c = (prev_ot.squeeze(-1) if prev_ot.ndim == 3 else prev_ot) * sigma_ot + mu_ot
            ot_traj = torch.cat([prev_c[:, -1:], p_ot_c], dim=1)  # (B, H+1)
            d_ot_dt = (ot_traj[:, 1:] - ot_traj[:, :-1]) / self.dt  # (B, H)
            eval_ot_c = p_ot_c
            eval_k = k
        else:
            d_ot_dt = (p_ot_c[:, 1:] - p_ot_c[:, :-1]) / self.dt  # (B, H-1)
            eval_ot_c = p_ot_c[:, 1:]
            eval_k = k[:, 1:]

        # Step 3: Ultimate top-oil rise DeltaTheta_{o,U}
        k_sq = torch.clamp(eval_k ** 2, min=0.0)
        delta_u = self.delta_theta_or * (((k_sq * self.r + 1.0) / (self.r + 1.0)) ** self.x)

        # Step 4: Ambient temperature handling
        if ambient_temp is not None:
            t_a = ambient_temp.squeeze(-1) if ambient_temp.ndim == 3 else ambient_temp
            if t_a.shape[1] > eval_ot_c.shape[1]:
                t_a = t_a[:, :eval_ot_c.shape[1]]
        else:
            t_a = self.theta_a

        # Step 5: Thermal inertia ODE right-hand side
        ode_rhs = (delta_u - (eval_ot_c - t_a)) / self.tau_o

        # Step 6: Physical residual in deg C / h
        residual = d_ot_dt - ode_rhs

        # Step 7: Scale-invariant loss normalized by sigma_ot
        loss = torch.mean((residual / (sigma_ot + 1e-8)) ** 2)
        return loss


def evaluate_dtr_metrics(
    pred_ot: Union[torch.Tensor, np.ndarray],
    true_ot: Union[torch.Tensor, np.ndarray],
    load_ratio: Union[torch.Tensor, np.ndarray],
    ot_alert_thresh: float = 90.0,
    hst_alert_thresh: float = 110.0,
    delta_theta_hr: float = IEEE_C57_91_Constants.DELTA_THETA_HR_DEFAULT,
    y: float = IEEE_C57_91_Constants.WINDING_EXPONENT_Y_DEFAULT,
    b_const: float = IEEE_C57_91_Constants.ARRHENIUS_B_DEFAULT,
    t_ref: float = IEEE_C57_91_Constants.T_REF_DEFAULT,
    eps: float = 1e-8,
    mu_ot: Optional[float] = None,
    sigma_ot: Optional[float] = None,
) -> Dict[str, float]:
    """
    Evaluates downstream Dynamic Thermal Rating (DTR) alert precision, recall, F1,
    lead-time warning steps, temperature MAE/RMSE in deg C, and insulation aging acceleration error.

    Parameters
    ----------
    pred_ot : Union[torch.Tensor, np.ndarray]
        Forecasted top-oil temperature.
    true_ot : Union[torch.Tensor, np.ndarray]
        Ground truth top-oil temperature.
    load_ratio : Union[torch.Tensor, np.ndarray]
        Per-unit transformer load ratio K.
    ot_alert_thresh : float
        Top-oil emergency alert threshold in deg C (default 90.0 C).
    hst_alert_thresh : float
        Winding hot-spot emergency alert threshold in deg C (default 110.0 C).
    mu_ot, sigma_ot : Optional[float]
        Optional training mean and std dev to un-normalize predictions and trues
        to physical degrees Celsius before thresholding and error evaluation.
    """
    if isinstance(pred_ot, torch.Tensor):
        p_ot = pred_ot.detach().cpu().numpy().ravel()
    else:
        p_ot = np.asarray(pred_ot, dtype=np.float64).ravel()

    if isinstance(true_ot, torch.Tensor):
        t_ot = true_ot.detach().cpu().numpy().ravel()
    else:
        t_ot = np.asarray(true_ot, dtype=np.float64).ravel()

    if isinstance(load_ratio, torch.Tensor):
        k = load_ratio.detach().cpu().numpy().ravel()
    else:
        k = np.asarray(load_ratio, dtype=np.float64).ravel()

    # Un-normalize to physical degrees Celsius if normalization statistics are supplied
    if mu_ot is not None or sigma_ot is not None:
        _mu = 0.0 if mu_ot is None else float(mu_ot)
        _sigma = 1.0 if sigma_ot is None else float(sigma_ot)
        p_ot = p_ot * _sigma + _mu
        t_ot = t_ot * _sigma + _mu

    # Calculate Hot-Spot Temperatures
    delta_h = delta_theta_hr * (np.maximum(k, 0.0) ** y)
    p_hst = p_ot + delta_h
    t_hst = t_ot + delta_h

    # Calculate Arrhenius aging rates V
    def calc_arrhenius(hst_arr: np.ndarray) -> np.ndarray:
        t_k = np.maximum(hst_arr + 273.15, 200.0)
        exp_arg = np.clip((b_const / (t_ref + 273.15)) - (b_const / t_k), -50.0, 50.0)
        return np.exp(exp_arg)

    p_v = calc_arrhenius(p_hst)
    t_v = calc_arrhenius(t_hst)

    # Helper for alert metrics
    def compute_alert_prf(p_arr: np.ndarray, t_arr: np.ndarray, thresh: float) -> Tuple[float, float, float]:
        p_bin = (p_arr >= thresh).astype(int)
        t_bin = (t_arr >= thresh).astype(int)
        tp = float(np.sum((p_bin == 1) & (t_bin == 1)))
        fp = float(np.sum((p_bin == 1) & (t_bin == 0)))
        fn = float(np.sum((p_bin == 0) & (t_bin == 1)))
        prec = tp / (tp + fp + eps)
        rec = tp / (tp + fn + eps)
        f1 = (2.0 * prec * rec) / (prec + rec + eps)
        return prec, rec, f1

    # Early warning lead-time calculation
    def compute_lead_time(p_arr: np.ndarray, t_arr: np.ndarray, thresh: float) -> float:
        t_idx = np.where(t_arr >= thresh)[0]
        p_idx = np.where(p_arr >= thresh)[0]
        if len(t_idx) > 0 and len(p_idx) > 0:
            return float(t_idx[0] - p_idx[0])
        return 0.0

    prec_ot, rec_ot, f1_ot = compute_alert_prf(p_ot, t_ot, ot_alert_thresh)
    prec_hst, rec_hst, f1_hst = compute_alert_prf(p_hst, t_hst, hst_alert_thresh)
    lead_time_ot = compute_lead_time(p_ot, t_ot, ot_alert_thresh)
    lead_time_hst = compute_lead_time(p_hst, t_hst, hst_alert_thresh)

    # Physical temperature errors (in deg C)
    mae_ot = float(np.mean(np.abs(p_ot - t_ot)))
    rmse_ot = float(np.sqrt(np.mean((p_ot - t_ot) ** 2)))
    mae_hst = float(np.mean(np.abs(p_hst - t_hst)))
    rmse_hst = float(np.sqrt(np.mean((p_hst - t_hst) ** 2)))

    # Insulation Aging Errors
    aging_mape = float(np.mean(np.abs(p_v - t_v) / (t_v + eps)) * 100.0)
    lol_true = float(np.sum(t_v))
    lol_pred = float(np.sum(p_v))
    lol_error = float(np.abs(lol_pred - lol_true) / (lol_true + eps) * 100.0)

    return {
        "dtr_precision_ot": prec_ot,
        "dtr_recall_ot": rec_ot,
        "dtr_f1_ot": f1_ot,
        "dtr_precision_hst": prec_hst,
        "dtr_recall_hst": rec_hst,
        "dtr_f1_hst": f1_hst,
        "mae_ot_celsius": mae_ot,
        "rmse_ot_celsius": rmse_ot,
        "mae_hst_celsius": mae_hst,
        "rmse_hst_celsius": rmse_hst,
        "aging_mape_percent": aging_mape,
        "aging_lol_error_percent": lol_error,
        "dtr_lead_time_ot_steps": lead_time_ot,
        "dtr_lead_time_hst_steps": lead_time_hst,
    }
