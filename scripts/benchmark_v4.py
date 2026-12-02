"""Benchmark v4 vs v2 vs baselines on ETTh1."""
import sys, torch, numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F
from models.wd_kan    import WD_KAN
from models.wd_kan_v4  import WD_KAN_v4

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')


class ETTDataset(Dataset):
    def __init__(self, data, seq_len, pred_len):
        self.data = data.astype('float32')
        self.seq_len = seq_len; self.pred_len = pred_len
    def __len__(self): return len(self.data) - self.seq_len - self.pred_len + 1
    def __getitem__(self, i):
        return (torch.from_numpy(self.data[i:i+self.seq_len, -1:]),
                torch.from_numpy(self.data[i+self.seq_len:i+self.seq_len+self.pred_len, -1:]))


class NLinear(torch.nn.Module):
    def __init__(self, s, p): super().__init__(); self.l = torch.nn.Linear(s, p)
    def forward(self, x):
        last = x[:,-1:,:]; return (self.l((x-last).squeeze(-1))+last.squeeze(-1)).unsqueeze(-1)
    def n_params(self): return sum(p.numel() for p in self.parameters() if p.requires_grad)


csv = pd.read_csv('ETDataset/ETT-small/ETTh1.csv').drop(columns=['date'], errors='ignore')
vals = csv.values.astype('float64')
sc = StandardScaler(); sc.fit(vals[:8640])
d  = sc.transform(vals).astype('float32')


def make_dl(seq_len, pred_len):
    kw = dict(batch_size=64, num_workers=0)
    return (
        DataLoader(ETTDataset(d[:8640], seq_len, pred_len), shuffle=True, drop_last=True, **kw),
        DataLoader(ETTDataset(d[8640-seq_len:11520], seq_len, pred_len), **kw),
        DataLoader(ETTDataset(d[11520-seq_len:14400], seq_len, pred_len), **kw),
    )


def run(model, name, seq_len, pred_len, epochs=20, patience=6, lr=1e-3):
    torch.manual_seed(1000); np.random.seed(1000)
    tr, va, te = make_dl(seq_len, pred_len)
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sc_ = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, state, stale, t0 = float('inf'), None, 0, time.time()

    for ep in range(epochs):
        model.train()
        for x, y in tr:
            opt.zero_grad()
            F.mse_loss(model(x.to(DEVICE)), y.to(DEVICE)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        sc_.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([F.mse_loss(model(x.to(DEVICE)), y.to(DEVICE)).item()
                                 for x, y in va]))
        if vl < best: best=vl; state={k:v.clone() for k,v in model.state_dict().items()}; stale=0
        else:
            stale += 1
            if stale >= patience: break

    model.load_state_dict(state)
    model.eval()
    ps, ts = [], []
    with torch.no_grad():
        for x, y in te: ps.append(model(x.to(DEVICE)).cpu()); ts.append(y)
    p = torch.cat(ps); t = torch.cat(ts)
    mse = F.mse_loss(p,t).item(); mae = (p-t).abs().mean().item()
    params = model.n_params() if hasattr(model, 'n_params') else \
             sum(pp.numel() for pp in model.parameters() if pp.requires_grad)
    print(f'  {name:<28} L={seq_len} H={pred_len}  '
          f'MSE={mse:.6f}  MAE={mae:.6f}  params={params:,}  t={time.time()-t0:.0f}s')
    return dict(name=name, L=seq_len, H=pred_len, mse=mse, mae=mae, params=params)


results = []
for SEQ, PRED in [(96, 96), (96, 192)]:
    print(f'\n--- L={SEQ} H={PRED} ---')
    results.append(run(NLinear(SEQ, PRED), 'NLinear', SEQ, PRED))
    results.append(run(WD_KAN(seq_len=SEQ, pred_len=PRED, wavelet_type='morlet'),
                       'WD-KAN-v2-Morlet', SEQ, PRED))
    results.append(run(WD_KAN_v4(seq_len=SEQ, pred_len=PRED),
                       'WD-KAN-v4 (TimeMix+Patch)', SEQ, PRED))

print(f'\n{"="*75}\nSUMMARY\n{"="*75}')
print(f'{"Model":<30} {"L":>4} {"H":>4} {"MSE":>10} {"MAE":>10} {"Params":>10}')
print('-'*72)
for r in results:
    flag = ' <<' if 'v4' in r['name'] else ''
    print(f"{r['name']:<30} {r['L']:>4} {r['H']:>4} {r['mse']:>10.6f} "
          f"{r['mae']:>10.6f} {r['params']:>10,}{flag}")

# vs NLinear
for H in [96, 192]:
    nl = next(r for r in results if r['name']=='NLinear' and r['H']==H)
    v4 = next(r for r in results if 'v4' in r['name'] and r['H']==H)
    diff = v4['mse'] - nl['mse']
    print(f'\nH={H}: v4 MSE={v4["mse"]:.6f}  NLinear={nl["mse"]:.6f}  '
          f'diff={diff:+.6f}  [{"WIN" if diff<0 else "LOSE"}]')
