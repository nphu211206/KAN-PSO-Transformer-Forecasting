"""
HPO with AIW_PSO (Adaptive Inertia Weight PSO)
===============================================
Nâng cấp từ OriginalPSO → AIW_PSO theo thieu1995/mealpy v3.x

Từ đọc mealpy/swarm_based/PSO.py:
  - AIW_PSO: inertia weight tự điều chỉnh theo fitness relative
  - API: Agent(solution=..., velocity=..., local_solution=...)
  - Objective: minimize val_MSE của WD-KAN

Hyperparameters được tối ưu:
  - lr           : [1e-4, 5e-3]
  - weight_decay : [1e-5, 1e-2]
  - num_wavelets : {3, 5, 7, 10}
  - wavelet_type : {mexican_hat, morlet, dog}
  - decomp_kernel: {15, 25, 35, 49}
  - dropout      : [0.0, 0.3]
"""

import sys
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, Any

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.wd_kan import WD_KAN

try:
    from mealpy import FloatVar, IntegerVar, StringVar, PSO
    HAS_MEALPY = True
except ImportError:
    HAS_MEALPY = False
    print("[WARN] mealpy not installed. Run: pip install mealpy")


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Decode PSO solution vector → WD_KAN kwargs ─────────────────────────────

def decode_solution(solution: np.ndarray) -> Dict[str, Any]:
    """Map PSO particle position → WD_KAN hyperparameters."""
    lr             = float(solution[0])    # [1e-4, 5e-3]
    weight_decay   = float(solution[1])    # [1e-5, 1e-2]
    num_wavelets   = int(round(solution[2]))  # {3..10}
    wavelet_idx    = int(round(solution[3]))  # {0,1,2}
    decomp_kernel  = int(round(solution[4]))  # {15,25,35,49} (odd)
    dropout        = float(solution[5])    # [0.0, 0.3]

    wavelet_type = ["mexican_hat", "morlet", "dog"][wavelet_idx % 3]
    decomp_options = [15, 25, 35, 49]
    dk = decomp_options[decomp_kernel % len(decomp_options)]

    return {
        "lr": lr,
        "weight_decay": weight_decay,
        "num_wavelets": max(1, min(10, num_wavelets)),
        "wavelet_type": wavelet_type,
        "decomp_kernel": dk,
        "dropout": max(0.0, min(0.4, dropout)),
    }


def objective_fn(
    solution: np.ndarray,
    train_dl,
    val_dl,
    seq_len: int = 96,
    pred_len: int = 96,
    epochs: int = 10,
    seed: int = 42,
) -> float:
    """Evaluate one PSO particle. Returns val_MSE (to minimize)."""
    torch.manual_seed(seed)
    hp = decode_solution(solution)

    model = WD_KAN(
        seq_len=seq_len, pred_len=pred_len,
        num_wavelets=hp["num_wavelets"],
        wavelet_type=hp["wavelet_type"],
        decomp_kernel=hp["decomp_kernel"],
        dropout=hp["dropout"],
    ).to(DEVICE)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=hp["lr"],
        weight_decay=hp["weight_decay"],
    )

    model.train()
    for ep in range(epochs):
        for x, y in train_dl:
            opt.zero_grad()
            F.mse_loss(model(x.to(DEVICE)), y.to(DEVICE)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    val_mse = []
    with torch.no_grad():
        for x, y in val_dl:
            val_mse.append(F.mse_loss(model(x.to(DEVICE)), y.to(DEVICE)).item())

    return float(np.mean(val_mse))


def run_aiw_pso_hpo(train_dl, val_dl, seq_len=96, pred_len=96,
                    n_particles=20, n_epochs_pso=30, n_epochs_train=10):
    """Run AIW_PSO to find optimal WD-KAN hyperparameters.

    AIW_PSO (Adaptive Inertia Weight PSO) from mealpy:
      - Inertia weight adjusts based on relative particle fitness
      - Better exploration-exploitation tradeoff than fixed-w PSO
    """
    if not HAS_MEALPY:
        print("mealpy required. Install: pip install mealpy")
        return None

    from mealpy import FloatVar, PSO

    # Define search space
    bounds = FloatVar(
        lb=[1e-4, 1e-5, 3,   0,   0,   0.0],
        ub=[5e-3, 1e-2, 10,  2.99, 3.99, 0.3],
        name="hp",
    )

    eval_count = [0]

    def fitness(solution):
        eval_count[0] += 1
        val_mse = objective_fn(solution, train_dl, val_dl,
                               seq_len=seq_len, pred_len=pred_len,
                               epochs=n_epochs_train)
        print(f"  [{eval_count[0]:3d}] hp={decode_solution(solution)}  val_MSE={val_mse:.6f}")
        return val_mse

    problem = {
        "bounds": bounds,
        "obj_func": fitness,
        "minmax": "min",
    }

    # AIW_PSO (Adaptive Inertia Weight — better than fixed-w OriginalPSO)
    optimizer = PSO.AIW_PSO(
        epoch=n_epochs_pso,
        pop_size=n_particles,
        c1=2.05, c2=2.05,
        alpha=0.4,        # positive constant for adaptive weight
    )

    print(f"\nRunning AIW_PSO: {n_particles} particles, {n_epochs_pso} iterations")
    g_best = optimizer.solve(problem)

    best_hp = decode_solution(g_best.solution)
    best_val = g_best.target.fitness

    print(f"\nBest HP found:")
    for k, v in best_hp.items():
        print(f"  {k}: {v}")
    print(f"Best val_MSE: {best_val:.6f}")

    return best_hp, best_val


if __name__ == "__main__":
    # Quick test (mock data)
    from torch.utils.data import DataLoader, TensorDataset

    mock_x = torch.randn(200, 96, 1)
    mock_y = torch.randn(200, 96, 1)
    ds = TensorDataset(mock_x, mock_y)
    dl = DataLoader(ds, batch_size=32)

    if HAS_MEALPY:
        print("Running AIW_PSO HPO demo (5 particles, 3 iter)...")
        best_hp, best_val = run_aiw_pso_hpo(
            dl, dl, n_particles=5, n_epochs_pso=3, n_epochs_train=2
        )
        print("Demo complete:", best_hp)
    else:
        print("Install mealpy: pip install mealpy")
        # Fallback: test objective_fn directly
        sol = np.array([1e-3, 1e-4, 5, 1, 1, 0.1])
        val = objective_fn(sol, dl, dl, epochs=2)
        print(f"Manual objective test: val_MSE={val:.6f}  OK")
