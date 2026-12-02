"""Quick smoke test for WD-KAN on ETTh1 H=96."""
import sys, torch, numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F
from models.wd_kan import WD_KAN, DLinear

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', DEVICE)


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
sc = StandardScaler()
sc.fit(vals[:train_end])
d = sc.transform(vals).astype('float32')

SEQ, PRED = 96, 96
kw = dict(batch_size=64, num_workers=0)
train_dl = DataLoader(ETTDataset(d[:train_end], SEQ, PRED), shuffle=True,
                      drop_last=True, **kw)   # drop_last avoids B=1 last-batch BN crash
val_dl   = DataLoader(ETTDataset(d[train_end-SEQ:val_end], SEQ, PRED), shuffle=False, **kw)
test_dl  = DataLoader(ETTDataset(d[val_end-SEQ:test_end],  SEQ, PRED), shuffle=False, **kw)
print(f'Train={len(train_dl.dataset)}, Val={len(val_dl.dataset)}, Test={len(test_dl.dataset)}')


def quick_train(model, name, seed=1000, epochs=10, patience=4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_val, best_state, stale, t0 = float('inf'), None, 0, time.time()

    for ep in range(epochs):
        model.train()
        for x, y in train_dl:
            opt.zero_grad()
            F.mse_loss(model(x.to(DEVICE)), y.to(DEVICE)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            vl = float(np.mean([
                F.mse_loss(model(x.to(DEVICE)), y.to(DEVICE)).item()
                for x, y in val_dl
            ]))
        if vl < best_val:
            best_val = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in test_dl:
            preds.append(model(x.to(DEVICE)).cpu())
            trues.append(y)

    pred = torch.cat(preds)
    true = torch.cat(trues)
    mse = F.mse_loss(pred, true).item()
    mae = (pred - true).abs().mean().item()
    elapsed = time.time() - t0
    print(f'  {name:<25}  MSE={mse:.6f}  MAE={mae:.6f}  time={elapsed:.1f}s')
    return mse, mae


print()
print('ETTh1 H=96 (10 epochs, seed=1000):')
print('-' * 60)

results = {}
for name, model in [
    ('WD-KAN-MexHat', WD_KAN(seq_len=SEQ, pred_len=PRED, wavelet_type='mexican_hat')),
    ('WD-KAN-Morlet',  WD_KAN(seq_len=SEQ, pred_len=PRED, wavelet_type='morlet')),
    ('WD-KAN-DoG',     WD_KAN(seq_len=SEQ, pred_len=PRED, wavelet_type='dog')),
    ('DLinear',        DLinear(seq_len=SEQ, pred_len=PRED)),
]:
    mse, mae = quick_train(model, name, seed=1000, epochs=10)
    results[name] = (mse, mae)

print()
best_wdkan = min((n, v) for n, v in results.items() if 'WD-KAN' in n)
dlinear_mse = results['DLinear'][0]
diff = best_wdkan[1][0] - dlinear_mse
print(f'Best WD-KAN: {best_wdkan[0]}  MSE={best_wdkan[1][0]:.6f}')
print(f'DLinear:               MSE={dlinear_mse:.6f}')
result_str = 'WIN' if diff < 0 else 'LOSE'
print(f'Diff: {diff:+.6f}  [{result_str}]')
print()
print('SMOKE TEST COMPLETE')
