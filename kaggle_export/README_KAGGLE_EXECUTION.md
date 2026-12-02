# Kaggle Dual-GPU Execution Guide for PSO-TCWavKAN
================================================================================
Scientific Integrity Protocol: Mandatory Human-in-the-Loop GPU Execution
Milestone M7 | Target Venue: Neural Computing and Applications (NCAA, Springer Nature)
================================================================================

## 1. Experimental Overview & Anti-Fabrication Mandate

This protocol governs the empirical execution of the **PSO-TCWavKAN** power transformer thermal dynamics forecasting architecture alongside 10 canonical baseline architectures across 5 datasets, 4 prediction horizons ($H \in \{96, 192, 336, 720\}$), and 5 deterministic random seeds ($[2024, 2025, 2026, 2027, 2028]$).

### Strict Anti-Fabrication Rule (Section 0 of ORIGINAL_REQUEST.md)
In Phase 1, all manuscript LaTeX tables and figures display compile-safe `\texttt{[PENDING\_KAGGLE\_RUN]}` placeholders. Zero numbers are simulated, estimated, or fabricated. 100% of the empirical numbers in the final NCAA manuscript will be computed directly by running `scripts/generate_all_artifacts.py` upon ingesting the authentic execution logs produced by this Kaggle run.

### Target Hardware Environment:
- **Platform**: Kaggle Notebook Environment
- **Accelerator**: **GPU T4 x2** (Dual NVIDIA Tesla T4, 16 GB GDDR6 VRAM each = 32 GB total)
- **CPU**: 4 vCPUs, ~30 GB RAM
- **Estimated Runtime**:
  - Smoke Mode (`--mode smoke`): ~2 minutes
  - Full Benchmark (10 models $\times$ 5 datasets $\times$ 4 horizons $\times$ 5 seeds = 1,000 runs): ~4.5 to 6.0 hours on Dual T4

---

## 2. Step-by-Step Kaggle Environment Setup

### Step 2.1: Create a Kaggle Notebook
1. Log in to your verified [Kaggle](https://www.kaggle.com/) account.
2. Ensure you have sufficient weekly GPU quota (Kaggle grants 30 hours of free GPU per week).
3. Click **+ Create** -> **New Notebook**.

### Step 2.2: Configure Hardware Accelerator & Persistence
In the right-hand **Notebook options** panel:
1. **Accelerator**: Select **GPU T4 x2** (Dual T4).  
   *(CRITICAL: Do NOT select single P100 or CPU).*
2. **Internet**: Toggle **ON** (Enabled).
3. **Persistence**: Select **Variables and Files** (or **Files only**).  
   *(CRITICAL: This ensures outputs written to `/kaggle/working` are preserved if the session disconnects).*
4. **Environment**: Select **Always use latest environment**.

---

## 3. Package Upload & Extraction

### Option A: Upload as a Kaggle Dataset (Recommended)
1. On your local machine, run:
   ```powershell
   python scripts/prepare_kaggle_package.py --output kaggle_export/kaggle_export.zip --include-data --verify
   ```
2. In the Kaggle notebook right-hand panel, click **+ Add Data** -> **Upload** -> select `kaggle_export/kaggle_export.zip`.
3. Set Dataset Title: `pso-tcwavkan-package` and click **Create**.
4. In the first code cell of your Kaggle notebook, execute:
   ```bash
   !mkdir -p /kaggle/working/KAN_PSO_Project
   !unzip -q -o /kaggle/input/pso-tcwavkan-package/kaggle_export.zip -d /kaggle/working/KAN_PSO_Project
   %cd /kaggle/working/KAN_PSO_Project
   ```

### Option B: Direct Drag-and-Drop / Upload
If uploaded directly into `/kaggle/working/`:
```bash
%cd /kaggle/working
!mkdir -p KAN_PSO_Project
!unzip -q -o kaggle_export.zip -d KAN_PSO_Project
%cd /kaggle/working/KAN_PSO_Project
```

---

## 4. Hardware Verification & Pre-Flight Sanity Check

Create a code cell to verify dual-GPU detection, CUDA compute capability, and package integrity:

```python
import torch
import sys
from pathlib import Path

print(f"Python Version:   {sys.version.split()[0]}")
print(f"PyTorch Version:  {torch.__version__}")
print(f"CUDA Available:   {torch.cuda.is_available()}")
print(f"GPU Device Count: {torch.cuda.device_count()}")

assert torch.cuda.device_count() >= 2, (
    "CRITICAL ERROR: Dual T4 GPUs not detected! "
    "Please verify Accelerator is set to 'GPU T4 x2' in Notebook options."
)

for i in range(torch.cuda.device_count()):
    name = torch.cuda.get_device_name(i)
    mem_gb = torch.cuda.get_device_properties(i).total_memory / (1024**3)
    print(f"  -> [Device cuda:{i}] {name} ({mem_gb:.2f} GB VRAM)")

# Verify modular imports
import models
import optim
import pipeline
from models.pso_tcwavkan import PSOTCWavKAN
from models.baselines import iTransformer, ModernTCN, FEDformer, PatchTST, TimeKAN, DLinear, NLinear, ThermalODE

print("\n[OK] All PSO-TCWavKAN modules and canonical baselines imported successfully.")
```

Also check GPU status via CLI:
```bash
!nvidia-smi
```

---

## 5. Execution Protocol

### Step 5.1: Rapid Dual-GPU Smoke Test (~2 minutes)
Before launching the multi-hour benchmark, run a smoke test to confirm worker queue operation, dual-GPU allocation, dynamic batch sizing, and checkpoint writing:

```bash
!python kaggle_export/runner_dual_gpu.py \
    --mode smoke \
    --gpu-count 2 \
    --results-dir results/kaggle_runs
```

Verify that:
- Worker 0 ran on `cuda:0` and Worker 1 on `cuda:1` (or device queue completed).
- `results/kaggle_runs/checkpoint_manifest.json` was created.
- `results/kaggle_runs/RUN_LOG.csv` contains the test trial.

### Step 5.2: Launch Full Publication Benchmark (Background with `nohup`)
To safeguard against accidental browser disconnects or notebook inactivity timeouts, execute the benchmark as a background process:

```bash
!nohup python -u kaggle_export/runner_dual_gpu.py \
    --mode all \
    --gpu-count 2 \
    --datasets ETTh1 ETTh2 ETTm1 ETTm2 external_transformer \
    --horizons 96 192 336 720 \
    --seeds 2024 2025 2026 2027 2028 \
    --results-dir results/kaggle_runs \
    --epochs 40 \
    --patience 10 \
    --time-limit-hours 8.5 \
    --resume > kaggle_execution.log 2>&1 &
```

### Step 5.3: Monitor Live Execution
Monitor background execution in real-time in a new notebook cell:

```bash
!tail -n 25 -f kaggle_execution.log
```

Or run this interactive Python progress tracker:

```python
import json
import time
from pathlib import Path
import pandas as pd

manifest_file = Path("results/kaggle_runs/checkpoint_manifest.json")
run_log_file = Path("results/kaggle_runs/RUN_LOG.csv")

if manifest_file.exists():
    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
        completed = data.get("completed_count", 0)
        failed = data.get("failed_count", 0)
        print(f"Tasks Completed: {completed} | Failed: {failed}")
    except Exception as e:
        print(f"Reading manifest: {e}")

if run_log_file.exists():
    df = pd.read_csv(run_log_file)
    print(f"\nRecent Completed Runs (Total: {len(df)}):")
    display(df.tail(5)[["task_key", "gpu_id", "test_mse", "test_mae", "training_time_sec"]])
```

---

## 6. Checkpoint Resume Protocol (Fault-Tolerant Multi-Session)

Kaggle enforces a 9-hour limit on interactive sessions and 12-hour limit on batch commit (`Save & Run All`). If your session disconnects or reaches the time limit:

1. Re-open your Kaggle notebook (with **Persistence: Variables and Files ON**).
2. Navigate to the working directory:
   ```bash
   %cd /kaggle/working/KAN_PSO_Project
   ```
3. Re-run the execution command with `--resume`:
   ```bash
   !python kaggle_export/runner_dual_gpu.py \
       --mode all \
       --gpu-count 2 \
       --results-dir results/kaggle_runs \
       --resume
   ```
4. The runner inspects `checkpoint_manifest.json` and verifies existing `.npz` files, instantly skipping all previously completed runs and picking up at the exact task where it was interrupted.

---

## 7. Results Packaging & Local Handoff to Phase 2

Once all benchmark runs complete:

### Step 7.1: Compress Results on Kaggle
Run the following cell to assemble the complete results archive:

```bash
%cd /kaggle/working/KAN_PSO_Project
!zip -q -r kaggle_runs.zip results/kaggle_runs/
!ls -lh kaggle_runs.zip
```

### Step 7.2: Download Results to Local Development Machine
1. In the right-hand Kaggle **File Explorer** (under `/kaggle/working/KAN_PSO_Project`):
2. Locate `kaggle_runs.zip`.
3. Click the three dots `...` next to `kaggle_runs.zip` -> **Download**.
4. Extract `kaggle_runs.zip` directly into your local project workspace:
   ```
   <PROJECT_ROOT>/results/kaggle_runs/
   ```
5. Confirm that the following files are present locally:
   - `results/kaggle_runs/checkpoint_manifest.json`
   - `results/kaggle_runs/RUN_LOG.csv`
   - `results/kaggle_runs/results_benchmark.csv`
   - `results/kaggle_runs/MASTER_BENCHMARK_RESULTS.csv`
   - `results/kaggle_runs/ABLATION_RESULTS.csv`
   - `results/kaggle_runs/EDGE_PROFILE.csv`
   - `results/kaggle_runs/pso_convergence.json`
   - `results/kaggle_runs/predictions/*.npz`

### Step 7.3: Trigger Automated Artifact Ingestion
On your local machine, run:

```powershell
python scripts/generate_all_artifacts.py --results_dir results/kaggle_runs --generate-figures --verbose
```

This immediately triggers **Empirical Ingestion Mode**:
- Parses real Kaggle CSV/JSON/NPZ logs.
- Calculates exact Student's $t_{n-1}$ confidence intervals, paired Wilcoxon signed-rank tests, Friedman/Nemenyi rankings, and DTR alert metrics.
- Populates real formatted numbers into LaTeX tables in `latex/tables/` (`table1_master_benchmark.tex` through `table5_edge_profile.tex` and statistical tables) and `macros_autogen.tex`.
- Generates 600 DPI publication figures in `figures/`.

---

## 8. Troubleshooting & FAQ

| Problem | Root Cause | Solution |
|---|---|---|
| **CUDA Out of Memory (OOM) on $H=720$** | High activation memory during backward pass on 16 GB T4 | Dynamic batch sizing automatically lowers batch size from 128 to 32 for $H \ge 336$. If OOM occurs, the runner automatically empties cache and retries with batch size 16. |
| **Worker Deadlock or Frozen Process** | Subprocess `fork` with active CUDA context in Jupyter | The runner employs dedicated thread workers with GIL-releasing PyTorch CUDA kernels. Do not force Python `fork` multiprocessing. |
| **Kaggle Kernel Session Timeout (9h / 12h)** | Large 1,000-run matrix taking multiple sessions | Launch with `--time-limit-hours 8.5` to exit cleanly before timeout. Reconnect and re-run with `--resume` to continue with zero duplicated work. |
| **Dataset Download Failure (urllib error)** | Internet toggled OFF in Kaggle notebook options | Ensure **Internet: ON** is selected in Kaggle Notebook options, or bundle all CSV datasets into the export zip using `prepare_kaggle_package.py --include-data`. |
| **Only 1 GPU Detected** | Accelerator set to single GPU P100 instead of Dual T4 | Go to Notebook options -> Accelerator -> Select **GPU T4 x2**. |
| **Shared Memory (`/dev/shm`) Bus Error** | `num_workers > 0` in PyTorch DataLoader exhausting Kaggle `/dev/shm` | Keep `num_workers=0` (default in `runner_dual_gpu.py`). |
