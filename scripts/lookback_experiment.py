"""
Critical experiment: Lookback window L=96 vs L=336 vs L=512
+ NLinear baseline comparison

Published papers (PatchTST, DLinear) mostly use L=336 for ETTh1.
This is often the biggest single factor in improving MSE.

Also adds NLinear as additional baseline.
"""
import sys, torch, numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F
from models.wd_kan    import WD_KAN
from models.wd_kan_v3  import WD_KAN_v3

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')


class ETTDataset(Dataset):
    def __init__(self, data, seq_len, pred_len):
        self.data = data.astype('float32')
        self.seq_len = seq_len
        self.pred_len = pred_len
    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1
    def __getitem__(self, idx):
        x = self.data[idx:idx+self.seq_len, -1:]
        y = self.data[idx+self.seq_len:idx+self.seq_len+self.pred_len, -1:]
        return torch.from_numpy(x), torch.from_numpy(y)


# ── Baselines ─────────────────────────────────────────────────────────────

class DLinear(torch.nn.Module):
    """Exact DLinear from LTSF-Linear paper (repeat-first/last padding)."""
    def __init__(self, seq_len, pred_len):
        super().__init__()
        self.avg = torch.nn.AvgPool1d(25, stride=1, padding=0)
        self.trend_lin  = torch.nn.Linear(seq_len, pred_len)
        self.season_lin = torch.nn.Linear(seq_len, pred_len)
        self.seq_len = seq_len

    def _decomp(self, x):
        pad = 12
        front = x[:, 0:1, :].repeat(1, pad, 1)
        end   = x[:, -1:, :].repeat(1, pad, 1)
        t = self.avg(torch.cat([front, x, end], 1).permute(0,2,1)).permute(0,2,1)
        return t, x - t

    def forward(self, x):
        t, s = self._decomp(x)
        return (self.trend_lin(t.squeeze(-1)) + self.season_lin(s.squeeze(-1))).unsqueeze(-1)

    def n_params(self): return sum(p.numel() for p in self.parameters() if p.requires_grad)


class NLinear(torch.nn.Module):
    """NLinear — subtract last value, then linear."""
    def __init__(self, seq_len, pred_len):
        super().__init__()
        self.linear = torch.nn.Linear(seq_len, pred_len)

    def forward(self, x):
        last = x[:, -1:, :]
        return (self.linear((x - last).squeeze(-1)) + last.squeeze(-1)).unsqueeze(-1)

    def n_params(self): return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Data & Training ────────────────────────────────────────────────────────

csv = pd.read_csv('ETDataset/ETT-small/ETTh1.csv').drop(columns=['date'], errors='ignore')
vals = csv.values.astype('float64')
TRAIN_END, VAL_END, TEST_END = 8640, 11520, 14400
sc = StandardScaler(); sc.fit(vals[:TRAIN_END])
d  = sc.transform(vals).astype('float32')


def make_loaders(seq_len, pred_len, batch_size=64):
    kw = dict(batch_size=batch_size, num_workers=0)
    return (
        DataLoader(ETTDataset(d[:TRAIN_END], seq_len, pred_len),
                   shuffle=True, drop_last=True, **kw),
        DataLoader(ETTDataset(d[TRAIN_END-seq_len:VAL_END], seq_len, pred_len),
                   shuffle=False, **kw),
        DataLoader(ETTDataset(d[VAL_END-seq_len:TEST_END],  seq_len, pred_len),
                   shuffle=False, **kw),
    )


def run(model, name, seq_len, pred_len, epochs=20, patience=6, lr=1e-3,
        seed=1000):
    torch.manual_seed(seed); np.random.seed(seed)
    train_dl, val_dl, test_dl = make_loaders(seq_len, pred_len)
    model = model.to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val, best_state, stale, t0 = float('inf'), None, 0, time.time()

    for ep in range(epochs):
        model.train()
        for x, y in train_dl:
            opt.zero_grad()
            F.mse_loss(model(x.to(DEVICE)), y.to(DEVICE)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = np.mean([F.mse_loss(model(x.to(DEVICE)),
                                     y.to(DEVICE)).item() for x, y in val_dl])
        if vl < best_val:
            best_val = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience: break

    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in test_dl:
            preds.append(model(x.to(DEVICE)).cpu()); trues.append(y)
    pred = torch.cat(preds); true = torch.cat(trues)
    mse = F.mse_loss(pred, true).item()
    mae = (pred - true).abs().mean().item()
    np_ = model.n_params() if hasattr(model, 'n_params') else sum(
        p.numel() for p in model.parameters() if p.requires_grad)
    elapsed = time.time() - t0
    print(f'  {name:<28}  L={seq_len}  H={pred_len}  '
          f'MSE={mse:.6f}  MAE={mae:.6f}  params={np_:,}  t={elapsed:.0f}s')
    return dict(name=name, L=seq_len, H=pred_len, mse=mse, mae=mae, params=np_)


results = []
PRED = 96

print(f'\n{"="*75}')
print(f'ETTh1 Univariate  H={PRED}  —  Lookback window comparison')
print(f'{"="*75}')

for L in [96, 336]:
    print(f'\n  -- L={L} --')
    # Baselines
    results.append(run(NLinear(L, PRED),  'NLinear',        L, PRED))
    results.append(run(DLinear(L, PRED),  'DLinear',        L, PRED))
    # WD-KAN v2
    results.append(run(
        WD_KAN(seq_len=L, pred_len=PRED, wavelet_type='morlet'),
        'WD-KAN-v2-Morlet', L, PRED
    ))
    # WD-KAN v3 — patch size must adapt to L
    patch_len = 16 if L <= 192 else 24
    results.append(run(
        WD_KAN_v3(seq_len=L, pred_len=PRED, wavelet_type='morlet',
                  patch_len=patch_len, patch_stride=patch_len//2,
                  decomp_kernels=[13, 25, 51]),
        'WD-KAN-v3-Morlet', L, PRED
    ))

print(f'\n{"="*75}')
print('FINAL TABLE')
print(f'{"="*75}')
print(f'{"Model":<28} {"L":>5} {"MSE":>10} {"MAE":>10} {"Params":>10}')
print('-' * 65)

# Sort by MSE
for r in sorted(results, key=lambda x: x['mse']):
    winner = ' <<< BEST' if r == min(results, key=lambda x: x['mse']) else ''
    print(f"{r['name']:<28} {r['L']:>5} {r['mse']:>10.6f} "
          f"{r['mae']:>10.6f} {r['params']:>10,}{winner}")

# Gap analysis
nlinear_96 = next(r for r in results if r['name']=='NLinear' and r['L']==96)
best_wdkan  = min((r for r in results if 'WD-KAN' in r['name']), key=lambda x: x['mse'])
print(f'\nBest WD-KAN:  {best_wdkan["name"]} L={best_wdkan["L"]}  MSE={best_wdkan["mse"]:.6f}')
print(f'NLinear L=96: MSE={nlinear_96["mse"]:.6f}')
gap = best_wdkan['mse'] - nlinear_96['mse']
print(f'Gap vs NLinear: {gap:+.6f}  ({"WD-KAN wins" if gap < 0 else "NLinear wins"})')
