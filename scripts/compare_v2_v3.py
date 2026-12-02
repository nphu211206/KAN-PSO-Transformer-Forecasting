"""Compare WD-KAN v2 vs v3 on ETTh1 H=96."""
import sys, torch, numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F
from models.wd_kan   import WD_KAN
from models.wd_kan_v3 import WD_KAN_v3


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


csv = pd.read_csv('ETDataset/ETT-small/ETTh1.csv').drop(columns=['date'], errors='ignore')
vals = csv.values.astype('float64')
train_end, val_end, test_end = 8640, 11520, 14400
sc = StandardScaler(); sc.fit(vals[:train_end])
d = sc.transform(vals).astype('float32')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')

results_all = []
for PRED in [96, 192]:
    SEQ = 96
    kw = dict(batch_size=64, num_workers=0)
    train_dl = DataLoader(ETTDataset(d[:train_end], SEQ, PRED), shuffle=True, drop_last=True, **kw)
    val_dl   = DataLoader(ETTDataset(d[train_end-SEQ:val_end], SEQ, PRED), shuffle=False, **kw)
    test_dl  = DataLoader(ETTDataset(d[val_end-SEQ:test_end],  SEQ, PRED), shuffle=False, **kw)

    def train(model, name, epochs=15, patience=5):
        model = model.to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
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
                vl = np.mean([F.mse_loss(model(x.to(DEVICE)), y.to(DEVICE)).item()
                              for x, y in val_dl])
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
                preds.append(model(x.to(DEVICE)).cpu())
                trues.append(y)
        pred = torch.cat(preds); true = torch.cat(trues)
        mse = F.mse_loss(pred, true).item()
        mae = (pred - true).abs().mean().item()
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        t = time.time() - t0
        print(f'  {name:<25}  H={PRED}  MSE={mse:.6f}  MAE={mae:.6f}  '
              f'params={params:,}  time={t:.0f}s')
        results_all.append({'model': name, 'H': PRED, 'MSE': mse, 'MAE': mae,
                            'params': params})
        return mse, mae

    print(f'\n--- H={PRED} ---')
    torch.manual_seed(1000); np.random.seed(1000)
    train(WD_KAN(seq_len=SEQ, pred_len=PRED, wavelet_type='morlet'), 'WD-KAN-v2-Morlet')
    torch.manual_seed(1000); np.random.seed(1000)
    train(WD_KAN_v3(seq_len=SEQ, pred_len=PRED, wavelet_type='morlet'), 'WD-KAN-v3-Morlet')
    torch.manual_seed(1000); np.random.seed(1000)
    train(WD_KAN_v3(seq_len=SEQ, pred_len=PRED, wavelet_type='mexican_hat',
                    patch_len=16, patch_stride=8, decomp_kernels=[13,25,51]),
          'WD-KAN-v3-MexHat')

print('\n' + '='*70)
print('SUMMARY')
print('='*70)
print(f"{'Model':<28} {'H':>4} {'MSE':>10} {'MAE':>10} {'Params':>10}")
print('-'*65)
for r in results_all:
    print(f"{r['model']:<28} {r['H']:>4} {r['MSE']:>10.6f} {r['MAE']:>10.6f} {r['params']:>10,}")

print('\nDone.')
