# -*- coding: utf-8 -*-
"""
==============================================================================
optim/bilevel_optimizer.py — Surrogate-Assisted Bilevel Structural Optimizer
==============================================================================
Milestone M2: Bilevel Swarm Optimization & Metaheuristic Scientists
Target Publication: Neural Computing and Applications (Springer Nature NCAA, Q1)

Coordinates outer-loop swarm metaheuristics (Canonical CLPSO, Standard PSO, LDW-PSO,
Random Search) over non-differentiable structural hyperparameters theta with inner-loop
AdamW gradient training on contiguous trailing proxy splits.

Mathematical Formulation:
  min_{theta in Theta} F(theta) = L_val(W*(theta); theta, D_sur_val)
  s.t. W*(theta) in argmin_W L_train(W; theta, D_sur_train)
==============================================================================
"""

from __future__ import annotations

import copy
import gc
import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ==============================================================================
# 1. Structural Hyperparameters Data Structure
# ==============================================================================

@dataclass(frozen=True)
class StructuralHyperparameters:
    """
    Immutable specification of non-differentiable structural hyperparameters theta.
    """
    k1: int               # Discrete short trend kernel size in {13, 25, 37}
    k2: int               # Discrete long trend kernel size in {25, 49, 73}
    K: int                # Discrete wavelet octave scales in {3, 4, 5, 6}
    p_drop: float         # Continuous DropKAN edge dropout rate in [0.0, 0.20]
    lambda_phys: float    # Continuous physics loss weight in [1e-5, 1e-1]
    eta: float            # Continuous AdamW learning rate in [1e-4, 1e-2]
    wd: float             # Continuous AdamW weight decay in [1e-5, 1e-2]

    def to_dict(self) -> Dict[str, Any]:
        """Converts to dictionary representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> StructuralHyperparameters:
        """Instantiates from dictionary representation."""
        return cls(
            k1=int(d["k1"]),
            k2=int(d["k2"]),
            K=int(d["K"]),
            p_drop=float(d["p_drop"]),
            lambda_phys=float(d["lambda_phys"]),
            eta=float(d["eta"]),
            wd=float(d["wd"]),
        )


# ==============================================================================
# 2. Search Space Definition & Bijective Mapping Engine
# ==============================================================================

class BilevelSearchSpace:
    """
    Bijective continuous embedding engine for the 7D structural search space theta:
      Normalized vector x in [0, 1]^7 <--> StructuralHyperparameters theta.

    Guarantees:
      1. Zero boundary bias via uniform Lebesgue measure partitioning for discrete variables.
      2. Exact bijectivity for continuous parameters.
      3. Idempotent cell-center mapping for discrete variables: decode(encode(theta)) == theta.
    """

    DIM: int = 7
    K1_CHOICES: Tuple[int, ...] = (13, 25, 37)
    K2_CHOICES: Tuple[int, ...] = (25, 49, 73)
    K_OCTAVE_CHOICES: Tuple[int, ...] = (3, 4, 5, 6)

    P_DROP_BOUNDS: Tuple[float, float] = (0.0, 0.20)
    LAMBDA_PHYS_LOG_BOUNDS: Tuple[float, float] = (-5.0, -1.0)
    ETA_LOG_BOUNDS: Tuple[float, float] = (-4.0, -2.0)
    WD_LOG_BOUNDS: Tuple[float, float] = (-5.0, -2.0)

    @classmethod
    def decode(cls, x: Union[Sequence[float], np.ndarray]) -> StructuralHyperparameters:
        """
        Decodes normalized continuous vector x in [0, 1]^7 to structural hyperparameters theta.
        """
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (cls.DIM,):
            raise ValueError(f"Expected position of shape ({cls.DIM},), got {arr.shape}")

        # Clamping to [0, 1] for defensive safety
        x_clamped = np.clip(arr, 0.0, 1.0)

        # 1. k1 in {13, 25, 37} (M=3)
        m1 = min(int(math.floor(x_clamped[0] * 3)), 2)
        k1 = cls.K1_CHOICES[m1]

        # 2. k2 in {25, 49, 73} (M=3)
        m2 = min(int(math.floor(x_clamped[1] * 3)), 2)
        k2 = cls.K2_CHOICES[m2]

        # 3. K in {3, 4, 5, 6} (M=4)
        m3 = min(int(math.floor(x_clamped[2] * 4)), 3)
        K = cls.K_OCTAVE_CHOICES[m3]

        # 4. p_drop in [0.0, 0.20] (linear)
        p_drop = cls.P_DROP_BOUNDS[0] + x_clamped[3] * (cls.P_DROP_BOUNDS[1] - cls.P_DROP_BOUNDS[0])

        # 5. lambda_phys in [1e-5, 1e-1] (log10)
        log_l = cls.LAMBDA_PHYS_LOG_BOUNDS[0] + x_clamped[4] * (
            cls.LAMBDA_PHYS_LOG_BOUNDS[1] - cls.LAMBDA_PHYS_LOG_BOUNDS[0]
        )
        lambda_phys = float(10.0 ** log_l)

        # 6. eta in [1e-4, 1e-2] (log10)
        log_eta = cls.ETA_LOG_BOUNDS[0] + x_clamped[5] * (
            cls.ETA_LOG_BOUNDS[1] - cls.ETA_LOG_BOUNDS[0]
        )
        eta = float(10.0 ** log_eta)

        # 7. wd in [1e-5, 1e-2] (log10)
        log_wd = cls.WD_LOG_BOUNDS[0] + x_clamped[6] * (
            cls.WD_LOG_BOUNDS[1] - cls.WD_LOG_BOUNDS[0]
        )
        wd = float(10.0 ** log_wd)

        return StructuralHyperparameters(
            k1=k1,
            k2=k2,
            K=K,
            p_drop=float(p_drop),
            lambda_phys=float(lambda_phys),
            eta=float(eta),
            wd=float(wd),
        )

    @classmethod
    def encode(cls, theta: StructuralHyperparameters) -> np.ndarray:
        """
        Encodes structural hyperparameters theta to normalized continuous position x in [0, 1]^7.
        Discrete variables are mapped to interval barycenters (cell centers).
        """
        x = np.zeros(cls.DIM, dtype=np.float64)

        # 1. k1
        idx1 = cls.K1_CHOICES.index(theta.k1)
        x[0] = (idx1 + 0.5) / 3.0

        # 2. k2
        idx2 = cls.K2_CHOICES.index(theta.k2)
        x[1] = (idx2 + 0.5) / 3.0

        # 3. K
        idx3 = cls.K_OCTAVE_CHOICES.index(theta.K)
        x[2] = (idx3 + 0.5) / 4.0

        # 4. p_drop
        x[3] = (theta.p_drop - cls.P_DROP_BOUNDS[0]) / (cls.P_DROP_BOUNDS[1] - cls.P_DROP_BOUNDS[0])

        # 5. lambda_phys
        log_l = math.log10(max(1e-12, theta.lambda_phys))
        x[4] = (log_l - cls.LAMBDA_PHYS_LOG_BOUNDS[0]) / (
            cls.LAMBDA_PHYS_LOG_BOUNDS[1] - cls.LAMBDA_PHYS_LOG_BOUNDS[0]
        )

        # 6. eta
        log_eta = math.log10(max(1e-12, theta.eta))
        x[5] = (log_eta - cls.ETA_LOG_BOUNDS[0]) / (
            cls.ETA_LOG_BOUNDS[1] - cls.ETA_LOG_BOUNDS[0]
        )

        # 7. wd
        log_wd = math.log10(max(1e-12, theta.wd))
        x[6] = (log_wd - cls.WD_LOG_BOUNDS[0]) / (
            cls.WD_LOG_BOUNDS[1] - cls.WD_LOG_BOUNDS[0]
        )

        return np.clip(x, 0.0, 1.0)

    @classmethod
    def sample_uniform(cls, rng: Optional[np.random.RandomState] = None) -> np.ndarray:
        """Draws a uniform continuous sample in [0, 1]^7."""
        if rng is None:
            return np.random.uniform(0.0, 1.0, size=cls.DIM)
        return rng.uniform(0.0, 1.0, size=cls.DIM)


# ==============================================================================
# 3. Bilevel Fitness Evaluation Interface
# ==============================================================================

def eval_surrogate_fitness(
    model_fn: Callable[[Dict[str, Any]], nn.Module],
    theta: Union[StructuralHyperparameters, Dict[str, Any]],
    sur_train_loader: DataLoader,
    sur_val_loader: DataLoader,
    epochs: int = 6,
    device: Union[str, torch.device] = "cuda",
    seed: Optional[int] = 42,
    is_amp: bool = False,
    grad_clip: float = 1.0,
    physics_loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
) -> float:
    """
    Evaluates candidate structural hyperparameter fitness on unseen surrogate validation data.

    Workflow:
      1. Resolves execution device and sets deterministic candidate seeds (if specified).
      2. Instantiates candidate PyTorch architecture via model_fn(theta_dict).
      3. Trains candidate model on sur_train_loader for N_epochs using AdamW(lr=eta, wd=wd)
         and Cosine Annealing.
      4. Evaluates pure MSE loss strictly on unseen sur_val_loader with torch.no_grad().
      5. Purges model, optimizer, and scaler from memory, invoking torch.cuda.empty_cache().

    Parameters
    ----------
    model_fn : Callable[[Dict[str, Any]], nn.Module]
        Factory function taking theta dictionary and returning instantiated nn.Module.
    theta : StructuralHyperparameters or Dict[str, Any]
        Candidate structural hyperparameters.
    sur_train_loader : DataLoader
        DataLoader for surrogate training partition.
    sur_val_loader : DataLoader
        DataLoader for holdout surrogate validation partition.
    epochs : int
        Number of inner-loop training epochs (default: 6, recommended: [5, 8]).
    device : str or torch.device
        Target hardware device ('cuda' or 'cpu').
    seed : int, optional
        Deterministic random seed for candidate weight initialization.
    is_amp : bool
        Whether to enable CUDA Automatic Mixed Precision.
    grad_clip : float
        Maximum gradient norm for clipping.
    physics_loss_fn : Callable, optional
        Function computing physics loss: physics_loss_fn(pred, x_b) -> Tensor.

    Returns
    -------
    fitness : float
        Validation MSE on sur_val_loader (lower is better; returns 1e6 on NaN/inf).
    """
    # 1. Resolve device
    if isinstance(device, str):
        dev = torch.device(device if torch.cuda.is_available() and "cuda" in device else "cpu")
    else:
        dev = device

    # 2. Deterministic candidate seeding
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # Convert theta to dict
    theta_dict = theta.to_dict() if isinstance(theta, StructuralHyperparameters) else dict(theta)

    # 3. Model construction
    model = model_fn(theta_dict).to(dev)

    # 4. Optimizer & Scheduler
    lr = float(theta_dict["eta"])
    wd = float(theta_dict["wd"])
    lambda_phys = float(theta_dict.get("lambda_phys", 0.0))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.1
    )

    use_cuda_amp = is_amp and dev.type == "cuda" and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp) if use_cuda_amp else None

    # 5. Inner-loop training phase
    for epoch in range(epochs):
        model.train()
        for x_b, y_b in sur_train_loader:
            x_b, y_b = x_b.to(dev), y_b.to(dev)
            optimizer.zero_grad()

            if use_cuda_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    pred = model(x_b)
                    if pred.shape != y_b.shape:
                        if pred.ndim == 3 and y_b.ndim == 3 and pred.shape[-1] != y_b.shape[-1]:
                            pred = pred[:, :, -1:]
                        elif pred.ndim == 2 and y_b.ndim == 3 and y_b.shape[-1] == 1:
                            pred = pred.unsqueeze(-1)
                        elif pred.ndim == 3 and y_b.ndim == 2:
                            pred = pred.squeeze(-1)
                    loss = F.mse_loss(pred, y_b)
                    if physics_loss_fn is not None and lambda_phys > 0.0:
                        p_loss = physics_loss_fn(pred, x_b)
                        loss = loss + lambda_phys * p_loss

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(x_b)
                if pred.shape != y_b.shape:
                    if pred.ndim == 3 and y_b.ndim == 3 and pred.shape[-1] != y_b.shape[-1]:
                        pred = pred[:, :, -1:]
                    elif pred.ndim == 2 and y_b.ndim == 3 and y_b.shape[-1] == 1:
                        pred = pred.unsqueeze(-1)
                    elif pred.ndim == 3 and y_b.ndim == 2:
                        pred = pred.squeeze(-1)
                loss = F.mse_loss(pred, y_b)
                if physics_loss_fn is not None and lambda_phys > 0.0:
                    p_loss = physics_loss_fn(pred, x_b)
                    loss = loss + lambda_phys * p_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

        scheduler.step()

    # 6. Evaluation phase strictly on unseen validation partition
    model.eval()
    total_sse = 0.0
    total_elements = 0

    with torch.no_grad():
        for x_b, y_b in sur_val_loader:
            x_b, y_b = x_b.to(dev), y_b.to(dev)
            pred = model(x_b)
            if pred.shape != y_b.shape:
                if pred.ndim == 3 and y_b.ndim == 3 and pred.shape[-1] != y_b.shape[-1]:
                    pred = pred[:, :, -1:]
                elif pred.ndim == 2 and y_b.ndim == 3 and y_b.shape[-1] == 1:
                    pred = pred.unsqueeze(-1)
                elif pred.ndim == 3 and y_b.ndim == 2:
                    pred = pred.squeeze(-1)

            sse = F.mse_loss(pred, y_b, reduction="sum").item()
            total_sse += sse
            total_elements += y_b.numel()

    fitness = total_sse / max(1, total_elements)
    if math.isnan(fitness) or math.isinf(fitness):
        fitness = 1e6

    # 7. Strict GPU memory hygiene
    del model, optimizer, scheduler
    if scaler is not None:
        del scaler
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return float(fitness)


# ==============================================================================
# 4. Bilevel Optimizer Coordinator Class
# ==============================================================================

class BilevelOptimizer:
    """
    Surrogate-Assisted Bilevel Optimizer coordinating outer-loop swarm metaheuristics
    (Canonical CLPSO, Standard PSO, LDW-PSO, Random Search) with inner-loop AdamW.
    """

    def __init__(
        self,
        swarm_optimizer: Any,
        model_fn: Callable[[Dict[str, Any]], nn.Module],
        sur_train_loader: DataLoader,
        sur_val_loader: DataLoader,
        search_space: Optional[BilevelSearchSpace] = None,
        surrogate_epochs: int = 6,
        device: Union[str, torch.device] = "cuda",
        eval_seed: int = 42,
        is_amp: bool = False,
        grad_clip: float = 1.0,
        physics_loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        verbose: bool = True,
    ) -> None:
        self.swarm = swarm_optimizer
        self.model_fn = model_fn
        self.sur_train_loader = sur_train_loader
        self.sur_val_loader = sur_val_loader
        self.search_space = search_space or BilevelSearchSpace()
        self.surrogate_epochs = int(surrogate_epochs)
        self.device = device
        self.eval_seed = int(eval_seed)
        self.is_amp = bool(is_amp)
        self.grad_clip = float(grad_clip)
        self.physics_loss_fn = physics_loss_fn
        self.verbose = bool(verbose)

        # Internal tracking
        self.eval_count = 0
        self.evaluation_history: List[Dict[str, Any]] = []

    def evaluate_fitness(self, position: np.ndarray) -> float:
        """
        Fitness evaluation callback passed to outer swarm optimizer:
          position in [0, 1]^7 -> decoded theta -> inner-loop surrogate fitness.
        """
        theta = self.search_space.decode(position)
        fitness = eval_surrogate_fitness(
            model_fn=self.model_fn,
            theta=theta,
            sur_train_loader=self.sur_train_loader,
            sur_val_loader=self.sur_val_loader,
            epochs=self.surrogate_epochs,
            device=self.device,
            seed=self.eval_seed,
            is_amp=self.is_amp,
            grad_clip=self.grad_clip,
            physics_loss_fn=self.physics_loss_fn,
        )

        self.eval_count += 1
        record = {
            "eval_idx": self.eval_count,
            "position": position.tolist(),
            "theta": theta.to_dict(),
            "fitness": float(fitness),
        }
        self.evaluation_history.append(record)

        if self.verbose and self.eval_count % 5 == 0:
            print(
                f"[Bilevel Evaluator #{self.eval_count:03d}] "
                f"k1={theta.k1}, k2={theta.k2}, K={theta.K}, p_drop={theta.p_drop:.3f}, "
                f"eta={theta.eta:.2e}, MSE={fitness:.6f}"
            )

        return float(fitness)

    def optimize(self) -> Tuple[StructuralHyperparameters, float, List[Dict[str, Any]]]:
        """
        Executes the bilevel optimization process.

        Returns
        -------
        best_theta : StructuralHyperparameters
            Global-best structural hyperparameter configuration.
        best_fitness : float
            Validation MSE achieved by best_theta.
        swarm_history : List[Dict[str, Any]]
            Per-generation history from outer swarm (fitness, diversity, gbest).
        """
        if self.verbose:
            print("=" * 78)
            print("Starting Surrogate-Assisted Bilevel Structural Optimization")
            print(
                f"Outer Optimizer: {self.swarm.__class__.__name__} | "
                f"Inner Epochs: {self.surrogate_epochs} | Device: {self.device}"
            )
            print("=" * 78)

        gbest_pos, gbest_fit = self.swarm.optimize(self.evaluate_fitness)
        best_theta = self.search_space.decode(gbest_pos)

        if self.verbose:
            print("=" * 78)
            print(f"Bilevel Optimization Complete! Global Best MSE: {gbest_fit:.6f}")
            print(f"Best Configuration: {best_theta.to_dict()}")
            print("=" * 78)

        history = getattr(self.swarm, "history", self.evaluation_history)
        return best_theta, float(gbest_fit), history


# ==============================================================================
# 5. Factory Adapter for PSOTCWavKAN
# ==============================================================================

def build_tcwavkan_from_theta(
    theta: Union[StructuralHyperparameters, Dict[str, Any]],
    sl: int = 96,
    pl: int = 96,
    d_model: int = 32,
    n_layers: int = 2,
    num_features: int = 1,
    **kwargs: Any,
) -> nn.Module:
    """
    Adapter mapping structural hyperparameters theta to PSOTCWavKAN constructor.
    """
    from models.pso_tcwavkan import PSOTCWavKAN

    if "seq_len" in kwargs:
        sl = kwargs.pop("seq_len")
    if "pred_len" in kwargs:
        pl = kwargs.pop("pred_len")

    d = theta.to_dict() if isinstance(theta, StructuralHyperparameters) else dict(theta)
    k1 = int(d["k1"])
    k2 = int(d["k2"])
    K = int(d["K"])
    drop = float(d["p_drop"])

    model = PSOTCWavKAN(
        sl=sl,
        pl=pl,
        d_model=d_model,
        n_layers=n_layers,
        K=K,
        drop=drop,
        kernel_sizes=(k1, k2),
        num_features=num_features,
        **kwargs,
    )
    model.K = K
    model.drop = drop
    model.kernel_sizes = (k1, k2)
    return model
