# -*- coding: utf-8 -*-
"""
==============================================================================
optim/clpso_surrogate.py — Leak-Free CLPSO Surrogate Optimization Pipeline
==============================================================================
Milestone 2: Algorithmic Optimization & Learning Rate Scheduling

Key Architectural Pillars:
  1. Strict 85/15 Disjoint Surrogate Partition:
     D_sur-train ∩ D_sur-val = ∅ strictly drawn from canonical training split
     fit with train-only StandardScaler (zero test/validation leakage).
  2. Leak-Free Particle Fitness Evaluation:
     Candidate Decomp_TCWavKAN_Master trained strictly on surrogate-train,
     evaluated exclusively on unseen surrogate-validation.
     Deletes candidate model, empties cache, and eliminates self-training bias.
  3. Clerc Constriction Factor CLPSO Swarm:
     chi = 2 / |2 - phi - sqrt(phi^2 - 4 * phi)| ≈ 0.72984 (phi=4.1, c1=c2=2.05).
     Comprehensive learning probabilities with tournament exemplar selection.
  4. Cosine Annealing with Warmup:
     5-epoch linear warmup followed by cosine annealing decay schedule.
==============================================================================
"""

import os
import math
import random
import gc
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.preprocessing import StandardScaler

from models.tcwavkan_master import Decomp_TCWavKAN_Master


# ==============================================================================
# 1. Dataset & Sliding Window Structures
# ==============================================================================

class ETTData(Dataset):
    """
    Sliding window dataset for time-series forecasting.
    Accepts 1D or 2D numpy array or torch Tensor of historical series values.
    Returns (x, y) where x is lookback window of shape (sl, C) and y is target of shape (pl, C).
    """

    def __init__(self, data: Union[np.ndarray, torch.Tensor], sl: int, pl: int) -> None:
        if isinstance(data, np.ndarray):
            if data.ndim == 1:
                data = data[:, np.newaxis]
            self.d = torch.tensor(data, dtype=torch.float32)
        elif isinstance(data, torch.Tensor):
            if data.dim() == 1:
                data = data.unsqueeze(-1)
            self.d = data.float()
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")
        self.sl = int(sl)
        self.pl = int(pl)

    def __len__(self) -> int:
        return max(0, len(self.d) - self.sl - self.pl + 1)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.d[idx : idx + self.sl], self.d[idx + self.sl : idx + self.sl + self.pl]


# ==============================================================================
# 2. Canonical Surrogate Partitioning Helpers
# ==============================================================================

def make_canonical_surrogate_split(
    total_samples: int,
    surrogate_frac: float = 0.15,
    train_val_split: float = 0.85,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """
    Canonical specification for leak-free surrogate splitting.
    Strictly partitions canonical training indices (< 0.70 * total_samples)
    into disjoint train (85%) and validation (15%) subsets.

    Guarantees:
      1. train_idx ∩ val_idx = ∅ (disjointness)
      2. all indices < int(total_samples * 0.70) (training partition isolation)
      3. len(train_idx) / (len(train_idx) + len(val_idx)) ≈ train_val_split
    """
    canonical_train_limit = int(total_samples * 0.70)
    rng = random.Random(seed)
    n_surrogate = max(32, int(canonical_train_limit * surrogate_frac))
    n_surrogate = min(n_surrogate, canonical_train_limit)
    sampled_indices = rng.sample(range(canonical_train_limit), n_surrogate)
    n_train = int(n_surrogate * train_val_split)
    train_idx = sampled_indices[:n_train]
    val_idx = sampled_indices[n_train:]
    return train_idx, val_idx


def make_surrogate_loaders(
    dataset_name: Union[str, np.ndarray, pd.DataFrame] = "ETTh1",
    sl: int = 96,
    pl: int = 96,
    bs: int = 32,
    pool_fraction: float = 0.15,
    split_ratio: float = 0.85,
    seed: int = 42,
    data_dir: Optional[str] = None,
    target_col: str = "OT",
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """
    Constructs leak-free surrogate train and validation DataLoaders:
    1. Extracts pool strictly from canonical training split D_train (first 70% of series)
       fitted with training-only StandardScaler (zero test/validation leakage).
    2. Builds sliding windows from the normalized training partition.
    3. Partitions the surrogate pool into strictly disjoint subsets:
       D_sur-train (85%) and D_sur-val (15%), such that D_sur-train ∩ D_sur-val = ∅.
    4. Returns sur_train_loader (shuffle=True) and sur_val_loader (shuffle=False).
    """
    # 1. Resolve raw data series
    if isinstance(dataset_name, str):
        clean_name = dataset_name.replace(".csv", "")
        csv_file = f"{clean_name}.csv"
        candidates = []
        if data_dir is not None:
            candidates.extend([os.path.join(data_dir, csv_file), os.path.join(data_dir, clean_name)])
        candidates.extend([
            os.path.join("data", csv_file),
            os.path.join("data", clean_name),
            os.path.join("ETDataset", "ETT-small", csv_file),
            os.path.join("ETDataset", "ETT-small", clean_name),
            f"/kaggle/input/ett-small/ETT-small/{csv_file}",
            f"/kaggle/input/etdataset/ETT-small/{csv_file}",
            f"/kaggle/input/ett-small/{csv_file}",
            f"/kaggle/input/etdataset/{csv_file}",
            f"../input/ett-small/ETT-small/{csv_file}",
            f"../input/ett-small/{csv_file}",
            csv_file,
            clean_name,
        ])
        filepath = None
        for c in candidates:
            if os.path.exists(c) and os.path.isfile(c):
                filepath = c
                break
        if filepath is None:
            # Auto-download from GitHub raw repository fallback
            data_urls = {
                "ETTh1": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
                "ETTh2": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv",
            }
            if clean_name in data_urls:
                os.makedirs("./data", exist_ok=True)
                dest = os.path.join("./data", csv_file)
                try:
                    print(f"Downloading {clean_name} from official repository to {dest}...")
                    import urllib.request
                    urllib.request.urlretrieve(data_urls[clean_name], dest)
                    if os.path.exists(dest) and os.path.getsize(dest) > 0:
                        filepath = dest
                except Exception as e:
                    print(f"Auto-download failed: {e}")
        if filepath is None:
            raise FileNotFoundError(
                f"Could not locate dataset '{dataset_name}' in search paths: {candidates}"
            )

        df = pd.read_csv(filepath)
        if target_col in df.columns:
            series = df[[target_col]].values.astype(np.float32)
        else:
            series = df.iloc[:, -1:].values.astype(np.float32)

    elif isinstance(dataset_name, pd.DataFrame):
        if target_col in dataset_name.columns:
            series = dataset_name[[target_col]].values.astype(np.float32)
        else:
            series = dataset_name.iloc[:, -1:].values.astype(np.float32)

    elif isinstance(dataset_name, np.ndarray):
        if dataset_name.ndim == 1:
            series = dataset_name[:, np.newaxis].astype(np.float32)
        else:
            series = dataset_name.astype(np.float32)

    else:
        raise TypeError(f"Unsupported dataset_name type: {type(dataset_name)}")

    # 2. Canonical training partition isolation (first 70% of series)
    total_raw = len(series)
    n_train_raw = int(total_raw * 0.70)
    scaler = StandardScaler()
    tr_scaled = scaler.fit_transform(series[:n_train_raw])

    # 3. Sliding window extraction over training series
    full_train_ds = ETTData(tr_scaled, sl, pl)
    total_windows = len(full_train_ds)
    if total_windows <= 0:
        raise ValueError(
            f"Insufficient series length ({n_train_raw}) for sequence length {sl} + horizon {pl}."
        )

    # 4. Disjoint 85/15 surrogate partition
    n_pool = max(bs * 2, int(total_windows * pool_fraction))
    n_pool = min(n_pool, total_windows)

    rng = random.Random(seed)
    sampled_indices = rng.sample(range(total_windows), n_pool)

    n_sur_train = int(n_pool * split_ratio)
    # Ensure both splits have at least 1 sample
    n_sur_train = max(1, min(n_sur_train, n_pool - 1))

    train_indices = sampled_indices[:n_sur_train]
    val_indices = sampled_indices[n_sur_train:]

    sur_train_ds = Subset(full_train_ds, train_indices)
    sur_val_ds = Subset(full_train_ds, val_indices)

    sur_train_loader = DataLoader(
        sur_train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    sur_val_loader = DataLoader(
        sur_val_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return sur_train_loader, sur_val_loader


# ==============================================================================
# 3. Particle Fitness Evaluation (Strict Generalization Holdout)
# ==============================================================================

def eval_particle_fitness(
    particle: Union[Sequence[float], np.ndarray, torch.Tensor],
    sur_train_loader: DataLoader,
    sur_val_loader: DataLoader,
    dev: Union[str, torch.device] = "cpu",
    n_epochs: int = 4,
    is_amp: bool = False,
    return_details: bool = False,
    **model_kwargs: Any,
) -> Union[float, Tuple[float, float, List[float]]]:
    """
    Evaluates candidate particle fitness strictly on unseen surrogate validation data,
    strictly eliminating candidate self-training evaluation.

    Candidate Parameters:
      particle[0]: omega0 (base wavelet frequency)
      particle[1]: log_scale (log10 wavelet scale s)
      particle[2]: log_alpha (log10 spectral soft-thresholding alpha)
      particle[3]: log_lr (log10 learning rate eta)

    Workflow:
      1. Instantiates candidate Decomp_TCWavKAN_Master.
      2. Trains candidate parameters on sur_train_loader for n_epochs
         using AdamW optimizer, gradient clipping (1.0), and optional AMP.
      3. Evaluates fitness strictly on unseen sur_val_loader under torch.no_grad().
      4. Explicitly deletes model/optimizer/scaler and releases GPU memory.
    """
    dev = torch.device(dev) if isinstance(dev, str) else dev
    omega0 = float(particle[0])
    log_scale = float(particle[1])
    log_alpha = float(particle[2])
    log_lr = float(particle[3])
    lr = float(10.0 ** log_lr)

    # Infer sequence length sl, forecast horizon pl, and channel dimension
    sample_batch = next(iter(sur_train_loader))
    x_samp, y_samp = sample_batch[0], sample_batch[1]
    sl = x_samp.shape[1]
    pl = y_samp.shape[1]
    num_features = x_samp.shape[2] if x_samp.dim() == 3 else 1

    # Default architectural configuration (safe fallback if unspecified)
    cfg: Dict[str, Any] = {
        "d_model": 32,
        "n_layers": 2,
        "K": 5,
        "drop": 0.05,
        "wavelet_type": "morlet",
        "use_harmonic_bank": True,
        "kernel_sizes": (25, 49),
        "use_router": True,
        "affine_revin": True,
    }
    cfg.update(model_kwargs)

    model = Decomp_TCWavKAN_Master(
        sl=sl,
        pl=pl,
        omega0=omega0,
        log_scale=log_scale,
        log_alpha=log_alpha,
        num_features=num_features,
        **cfg,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    use_cuda_amp = is_amp and dev.type == "cuda" and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda") if use_cuda_amp else None

    # Phase 1: Train candidate strictly on sur_train_loader
    model.train()
    last_train_loss = 0.0
    for epoch in range(n_epochs):
        train_batch_losses = []
        for x_b, y_b in sur_train_loader:
            x_b = x_b.to(dev)
            y_b = y_b.to(dev)
            optimizer.zero_grad()

            if use_cuda_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    pred = model(x_b)
                    loss = F.mse_loss(pred, y_b)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(x_b)
                loss = F.mse_loss(pred, y_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            train_batch_losses.append(loss.item())

        if train_batch_losses:
            last_train_loss = float(np.mean(train_batch_losses))

    # Phase 2: Evaluate candidate strictly on unseen sur_val_loader
    model.eval()
    val_losses: List[float] = []
    with torch.no_grad():
        for x_b, y_b in sur_val_loader:
            x_b = x_b.to(dev)
            y_b = y_b.to(dev)
            pred = model(x_b)
            loss = F.mse_loss(pred, y_b)
            val_losses.append(float(loss.item()))

    fitness = float(np.mean(val_losses)) if len(val_losses) > 0 else 999.0
    if math.isnan(fitness) or math.isinf(fitness):
        fitness = 999.0

    # Memory cleanup: delete model and flush caches
    del model, optimizer
    if scaler is not None:
        del scaler
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    if return_details:
        return fitness, last_train_loss, val_losses
    return fitness


# ==============================================================================
# 4. Constriction Factor and CLPSO Swarm
# ==============================================================================

def compute_clerc_constriction(c1: float = 2.05, c2: float = 2.05) -> float:
    """
    Compute Clerc & Kennedy (2002) constriction factor chi:
      chi = 2 / |2 - phi - sqrt(phi^2 - 4 * phi)| where phi = c1 + c2 > 4.
    For c1=c2=2.05, phi=4.1, chi evaluates to ~0.72984.
    """
    phi = c1 + c2
    if phi <= 4.0:
        raise ValueError(f"phi must be > 4.0, got {phi}")
    denom = abs(2.0 - phi - math.sqrt(phi * phi - 4.0 * phi))
    return 2.0 / denom


def compute_comprehensive_learning_probabilities(n_particles: int) -> np.ndarray:
    """
    Computes comprehensive learning probabilities for Np particles:
      Pc_i = 0.05 + 0.45 * (exp(10 * (i - 1) / (Np - 1)) - 1) / (exp(10) - 1) for i in 1..Np.
    Ensures:
      Pc_1 = 0.05, Pc_Np = 0.50, and strict monotonic increase across i.
    """
    if n_particles <= 1:
        return np.array([0.05], dtype=np.float64)
    exp10_minus_1 = math.exp(10.0) - 1.0
    pcs = []
    for i in range(n_particles):
        ratio = (math.exp(10.0 * i / (n_particles - 1)) - 1.0) / exp10_minus_1
        pc = 0.05 + 0.45 * ratio
        pcs.append(pc)
    return np.array(pcs, dtype=np.float64)


class CLPSOSwarm:
    """
    Comprehensive Learning Particle Swarm Optimizer (CLPSO) with Clerc Constriction Factor.
    References:
      - Clerc & Kennedy (2002): Constriction factor chi = 0.72984 (phi=4.1, c1=c2=2.05).
      - Liang et al. (2006): Comprehensive learning strategy with tournament exemplar selection.

    Search Bounds (Default):
      omega0: [3.0, 8.0]
      log_scale: [-2.5, 0.0]
      log_alpha: [-5.0, -2.0]
      log_lr: [-3.0, -2.0]
    """

    def __init__(
        self,
        n_particles: int = 5,
        n_iterations: int = 5,
        lb: Optional[Sequence[float]] = None,
        ub: Optional[Sequence[float]] = None,
        c1: float = 2.05,
        c2: float = 2.05,
        refresh_gap: int = 5,
        seed: int = 42,
    ) -> None:
        self.n_particles = int(n_particles)
        self.n_iterations = int(n_iterations)

        # Default bounds: [omega0, log_scale, log_alpha, log_lr]
        if lb is None:
            self.lb = np.array([3.0, -2.5, -5.0, -3.0], dtype=np.float64)
        else:
            self.lb = np.array(lb, dtype=np.float64)

        if ub is None:
            self.ub = np.array([8.0, 0.0, -2.0, -2.0], dtype=np.float64)
        else:
            self.ub = np.array(ub, dtype=np.float64)

        self.dim = len(self.lb)
        if len(self.ub) != self.dim:
            raise ValueError(f"lb and ub dimension mismatch: {len(self.lb)} vs {len(self.ub)}")

        self.c1 = float(c1)
        self.c2 = float(c2)
        self.phi = self.c1 + self.c2
        self.chi = compute_clerc_constriction(self.c1, self.c2)
        self.refresh_gap = int(refresh_gap)
        self.seed = int(seed)
        self.rng = np.random.RandomState(seed)

        # Comprehensive learning probabilities
        self.pc = compute_comprehensive_learning_probabilities(self.n_particles)

        # Maximum velocity per dimension (20% of range)
        self.v_max = 0.20 * (self.ub - self.lb)

        # Swarm state
        self.positions = np.zeros((self.n_particles, self.dim), dtype=np.float64)
        self.velocities = np.zeros((self.n_particles, self.dim), dtype=np.float64)
        self.pbest_positions = np.zeros((self.n_particles, self.dim), dtype=np.float64)
        self.pbest_fitness = np.full(self.n_particles, fill_value=np.inf, dtype=np.float64)
        self.gbest_position = np.zeros(self.dim, dtype=np.float64)
        self.gbest_fitness = float("inf")
        self.exemplars = np.zeros((self.n_particles, self.dim), dtype=np.int32)
        self.stagnation_counts = np.zeros(self.n_particles, dtype=np.int32)
        self.history: List[Dict[str, Any]] = []

        self._initialized = False

    def init_swarm(self) -> None:
        """Initializes particle positions uniformly in [lb, ub] and bounded initial velocities."""
        for d in range(self.dim):
            self.positions[:, d] = self.rng.uniform(self.lb[d], self.ub[d], size=self.n_particles)
        self.velocities = self.rng.uniform(-self.v_max, self.v_max, size=(self.n_particles, self.dim))
        self.pbest_positions = np.copy(self.positions)
        self.pbest_fitness = np.full(self.n_particles, fill_value=np.inf, dtype=np.float64)
        self.gbest_fitness = float("inf")
        self.stagnation_counts = np.zeros(self.n_particles, dtype=np.int32)
        self._select_all_exemplars()
        self._initialized = True

    def _select_exemplar_for_particle(self, particle_idx: int) -> np.ndarray:
        """
        Tournament selection for exemplar particles per dimension:
        For dimension d:
          r ~ U(0, 1)
          if r < Pc_i:
            tournament between two randomly chosen particles p1, p2
            winner (better pbest_fitness) is selected as exemplar for dimension d
          else:
            exemplar is particle_idx itself
        If all dimensions select particle_idx, force one random dimension to select another particle.
        """
        exemplar_vec = np.full(self.dim, fill_value=particle_idx, dtype=np.int32)
        for d in range(self.dim):
            if self.rng.rand() < self.pc[particle_idx]:
                candidates = self.rng.choice(
                    self.n_particles,
                    size=2,
                    replace=False if self.n_particles > 1 else True,
                )
                p1, p2 = candidates[0], candidates[1]
                if self.pbest_fitness[p1] <= self.pbest_fitness[p2]:
                    exemplar_vec[d] = p1
                else:
                    exemplar_vec[d] = p2
            else:
                exemplar_vec[d] = particle_idx

        # Prevent particle from solely learning from itself if n_particles > 1
        if self.n_particles > 1 and np.all(exemplar_vec == particle_idx):
            rand_dim = self.rng.randint(0, self.dim)
            other_particles = [p for p in range(self.n_particles) if p != particle_idx]
            exemplar_vec[rand_dim] = self.rng.choice(other_particles)

        return exemplar_vec

    def _select_all_exemplars(self) -> None:
        for i in range(self.n_particles):
            self.exemplars[i] = self._select_exemplar_for_particle(i)

    def step(self, fitness_fn: Callable[[np.ndarray], float]) -> float:
        """
        Performs one generation iteration:
          1. Evaluates fitness for all particles.
          2. Updates personal bests and global best.
          3. Updates stagnation counters and refreshes exemplars if needed.
          4. Updates velocities using Clerc constriction factor chi and exemplars.
          5. Updates positions and clamps strictly to [lb, ub].
        Returns current gbest_fitness.
        """
        if not self._initialized:
            self.init_swarm()

        # Step 1: Evaluate fitness
        current_fitnesses = []
        for i in range(self.n_particles):
            pos = self.positions[i]
            fit = float(fitness_fn(pos))
            current_fitnesses.append(fit)

            # Update personal best
            if fit < self.pbest_fitness[i]:
                self.pbest_fitness[i] = fit
                self.pbest_positions[i] = np.copy(pos)
                self.stagnation_counts[i] = 0
            else:
                self.stagnation_counts[i] += 1

            # Update global best
            if fit < self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_position = np.copy(pos)

        # Refresh exemplars for particles that haven't improved for refresh_gap iterations
        for i in range(self.n_particles):
            if self.stagnation_counts[i] >= self.refresh_gap:
                self.exemplars[i] = self._select_exemplar_for_particle(i)
                self.stagnation_counts[i] = 0

        # Record generation history
        self.history.append({
            "iteration": len(self.history),
            "gbest_fitness": float(self.gbest_fitness),
            "gbest_position": self.gbest_position.copy().tolist(),
            "mean_fitness": float(np.mean(current_fitnesses)),
            "min_fitness": float(np.min(current_fitnesses)),
        })

        # Step 2: Update velocities and positions
        for i in range(self.n_particles):
            for d in range(self.dim):
                ex_idx = self.exemplars[i, d]
                ex_pos = self.pbest_positions[ex_idx, d]
                pbest_pos = self.pbest_positions[i, d]
                curr_pos = self.positions[i, d]

                # Clerc constriction velocity update
                r1 = self.rng.rand()
                r2 = self.rng.rand()
                v_new = self.chi * (
                    self.velocities[i, d]
                    + self.c1 * r1 * (pbest_pos - curr_pos)
                    + self.c2 * r2 * (ex_pos - curr_pos)
                )

                # Velocity bounding
                v_new = np.clip(v_new, -self.v_max[d], self.v_max[d])
                self.velocities[i, d] = v_new

                # Position update and clamp strictly to [lb, ub]
                pos_new = np.clip(curr_pos + v_new, self.lb[d], self.ub[d])
                self.positions[i, d] = pos_new

        return self.gbest_fitness

    def optimize(
        self,
        fitness_fn: Callable[[np.ndarray], float],
        verbose: bool = True,
    ) -> Tuple[np.ndarray, float]:
        """
        Runs the full optimization loop for n_iterations.
        Returns: (gbest_position, gbest_fitness)
        """
        if not self._initialized:
            self.init_swarm()

        for it in range(self.n_iterations):
            gbest = self.step(fitness_fn)
            if verbose:
                print(
                    f"[CLPSO Iter {it + 1}/{self.n_iterations}] Current gbest MSE: {gbest:.6f} | "
                    f"Params: {np.round(self.gbest_position, 4)}"
                )

        return self.gbest_position.copy(), float(self.gbest_fitness)


# ==============================================================================
# 5. Learning Rate Scheduling & Dynamic Batch Sizing
# ==============================================================================

def get_cosine_warmup_lr(
    epoch: int,
    total_epochs: int,
    warmup_epochs: int = 5,
    lr_min: float = 1e-5,
    lr_max: float = 5e-3,
) -> float:
    """
    Canonical 5-epoch linear warmup followed by cosine annealing decay schedule.
    """
    if epoch < warmup_epochs:
        return lr_min + (lr_max - lr_min) * (epoch / max(1, warmup_epochs))
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_min + (lr_max - lr_min) * cosine_decay


def get_dynamic_batch_size(horizon: int) -> int:
    """
    Canonical dynamic batch sizing policy:
    128 for short horizons (H <= 192), 32 for long horizons (H >= 336).
    """
    if horizon <= 192:
        return 128
    return 32


class CosineWarmupScheduler:
    """
    Learning rate scheduler implementing 5-epoch linear warmup
    followed by cosine annealing decay.
    Compatible with standard PyTorch optimizers.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_epochs: int,
        warmup_epochs: int = 5,
        lr_min: float = 1e-5,
        lr_max: Optional[float] = None,
        last_epoch: int = -1,
    ) -> None:
        self.optimizer = optimizer
        self.total_epochs = int(total_epochs)
        self.warmup_epochs = int(warmup_epochs)
        self.lr_min = float(lr_min)
        if lr_max is not None:
            self.base_lrs = [float(lr_max)] * len(optimizer.param_groups)
        else:
            self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.last_epoch = last_epoch
        self.step()

    def get_lr(self) -> List[float]:
        return [
            get_cosine_warmup_lr(
                epoch=self.last_epoch,
                total_epochs=self.total_epochs,
                warmup_epochs=self.warmup_epochs,
                lr_min=self.lr_min,
                lr_max=base_lr,
            )
            for base_lr in self.base_lrs
        ]

    def step(self, epoch: Optional[int] = None) -> None:
        if epoch is None:
            self.last_epoch += 1
        else:
            self.last_epoch = int(epoch)
        values = self.get_lr()
        for param_group, lr in zip(self.optimizer.param_groups, values):
            param_group["lr"] = lr

    def get_last_lr(self) -> List[float]:
        return [group["lr"] for group in self.optimizer.param_groups]
