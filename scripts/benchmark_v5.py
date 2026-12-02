"""Final benchmark: v5 (NLinear+WavKAN) vs all baselines."""
import sys, torch, numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F
from models.wd_kan_v5 import WD_KAN_v5

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')


class ETTDataset(Dataset):
    def __init__(self, data, sl, pl):
        self.data=data.astype('float32'); self.sl=sl; self.pl=pl
    def __len__(self): return len(self.data)-self.sl-self.pl+1
    def __getitem__(self, i):
        return (torch.from_numpy(self.data[i:i+self.sl,-1:]),
                torch.from_numpy(self.data[i+self.sl:i+self.sl+self.pl,-1:]))


class NLinear(torch.nn.Module):
    def __init__(self, s, p): super().__init__(); self.l=torch.nn.Linear(s,p)
    def forward(self, x):
        last=x[:,-1:,:]; return (self.l((x-last).squeeze(-1))+last.squeeze(-1)).unsqueeze(-1)
    def n_params(self): return sum(p.numel() for p in self.parameters() if p.requires_grad)


class DLinear(torch.nn.Module):
    def __init__(self, s, p):
        super().__init__()
        self.avg=torch.nn.AvgPool1d(25,stride=1,padding=0)
        self.tl=torch.nn.Linear(s,p); self.sl=torch.nn.Linear(s,p)
    def _d(self, x):
        pad=12; f=x[:,0:1,:].repeat(1,pad,1); e=x[:,-1:,:].repeat(1,pad,1)
        t=self.avg(torch.cat([f,x,e],1).permute(0,2,1)).permute(0,2,1); return t,x-t
    def forward(self, x):
        t,s=self._d(x); return (self.tl(t.squeeze(-1))+self.sl(s.squeeze(-1))).unsqueeze(-1)
    def n_params(self): return sum(p.numel() for p in self.parameters() if p.requires_grad)


csv = pd.read_csv('ETDataset/ETT-small/ETTh1.csv').drop(columns=['date'],errors='ignore')
vals = csv.values.astype('float64')
sc = StandardScaler(); sc.fit(vals[:8640])
d  = sc.transform(vals).astype('float32')


def make_dl(sl, pl, bs=64):
    kw = dict(batch_size=bs, num_workers=0)
    return (DataLoader(ETTDataset(d[:8640],sl,pl),shuffle=True,drop_last=True,**kw),
            DataLoader(ETTDataset(d[8640-sl:11520],sl,pl),**kw),
            DataLoader(ETTDataset(d[11520-sl:14400],sl,pl),**kw))


def run(model, name, sl, pl, epochs=25, patience=8, lr=1e-3, seed=1000):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, te = make_dl(sl, pl)
    model = model.to(DEVICE)
    opt  = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, state, stale, t0 = float('inf'), None, 0, time.time()

    for ep in range(epochs):
        model.train()
        for x, y in tr:
            opt.zero_grad()
            F.mse_loss(model(x.to(DEVICE)), y.to(DEVICE)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([F.mse_loss(model(x.to(DEVICE)),
                                            y.to(DEVICE)).item() for x, y in va]))
        if vl < best:
            best=vl; state={k:v.clone() for k,v in model.state_dict().items()}; stale=0
        else:
            stale += 1
            if stale >= patience: break

    model.load_state_dict(state)
    model.eval()
    ps, ts = [], []
    with torch.no_grad():
        for x, y in te: ps.append(model(x.to(DEVICE)).cpu()); ts.append(y)
    p=torch.cat(ps); t=torch.cat(ts)
    mse=F.mse_loss(p,t).item(); mae=(p-t).abs().mean().item()
    params = model.n_params() if hasattr(model,'n_params') else \
             sum(pp.numel() for pp in model.parameters() if pp.requires_grad)
    extra = ''
    if hasattr(model, 'get_alpha_stats'):
        a = model.get_alpha_stats()
        extra = f'  alpha_mean={a["mean"]:.4f}'
    print(f'  {name:<30} L={sl} H={pl}  MSE={mse:.6f}  MAE={mae:.6f}'
          f'  params={params:,}  t={time.time()-t0:.0f}s{extra}')
    return dict(name=name, L=sl, H=pl, mse=mse, mae=mae, params=params)


results = []
for SL, PL in [(96, 96), (336, 96), (96, 192), (336, 192)]:
    print(f'\n{"="*65}\nL={SL}  H={PL}\n{"="*65}')
    results.append(run(NLinear(SL,PL),  'NLinear',               SL, PL))
    results.append(run(DLinear(SL,PL),  'DLinear',               SL, PL))
    results.append(run(WD_KAN_v5(seq_len=SL, pred_len=PL,
                                  wavelet_type='morlet', alpha_init=0.01),
                       'WD-KAN-v5-Morlet',  SL, PL))

print(f'\n{"="*72}\nFINAL TABLE\n{"="*72}')
print(f'{"Model":<32} {"L":>4} {"H":>4} {"MSE":>10} {"MAE":>10} {"Params":>10}')
print('-'*65)

for sl in sorted(set(r['L'] for r in results)):
    for pl in sorted(set(r['H'] for r in results)):
        sub = [r for r in results if r['L']==sl and r['H']==pl]
        if not sub: continue
        sub_sorted = sorted(sub, key=lambda r: r['mse'])
        for r in sub_sorted:
            flag = ' <<< OURS' if 'v5' in r['name'] else ''
            best_flag = ' BEST' if r == sub_sorted[0] else ''
            print(f"{r['name']:<32} {r['L']:>4} {r['H']:>4} {r['mse']:>10.6f}"
                  f" {r['mae']:>10.6f} {r['params']:>10,}{flag}{best_flag}")

# Win/lose summary
print('\nWIN/LOSE vs NLinear:')
v5s = [r for r in results if 'v5' in r['name']]
nls = [r for r in results if r['name']=='NLinear']
for v in v5s:
    nl = next((r for r in nls if r['L']==v['L'] and r['H']==v['H']), None)
    if nl:
        d = v['mse'] - nl['mse']
        print(f"  L={v['L']:3d} H={v['H']:3d}: v5={v['mse']:.6f} NL={nl['mse']:.6f}"
              f" diff={d:+.6f} [{'WIN' if d<0 else 'LOSE'}]")
