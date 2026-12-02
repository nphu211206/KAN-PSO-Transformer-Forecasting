"""
Full benchmark: WD-KAN v5 vs NLinear vs DLinear
4 horizons × 2 datasets × 2 lookbacks × 5 seeds
"""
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
    def n_params(self): return sum(pp.numel() for pp in self.parameters() if pp.requires_grad)


class DLinear(torch.nn.Module):
    def __init__(self, s, p):
        super().__init__()
        self.avg=torch.nn.AvgPool1d(25,stride=1,padding=0)
        self.tl=torch.nn.Linear(s,p); self.sl2=torch.nn.Linear(s,p)
    def _d(self, x):
        pad=12; f=x[:,0:1,:].repeat(1,pad,1); e=x[:,-1:,:].repeat(1,pad,1)
        t=self.avg(torch.cat([f,x,e],1).permute(0,2,1)).permute(0,2,1); return t,x-t
    def forward(self, x):
        t,s=self._d(x); return (self.tl(t.squeeze(-1))+self.sl2(s.squeeze(-1))).unsqueeze(-1)
    def n_params(self): return sum(pp.numel() for pp in self.parameters() if pp.requires_grad)


CUTS = {"ETTh1": (8640,11520,14400), "ETTh2": (8640,11520,14400)}
PATHS = {
    "ETTh1": "ETDataset/ETT-small/ETTh1.csv",
    "ETTh2": "ETDataset/ETT-small/ETTh2.csv",
}


def load(dataset, sl, pl, bs=64):
    csv = pd.read_csv(PATHS[dataset]).drop(columns=['date'],errors='ignore')
    v   = csv.values.astype('float64')
    te, ve, tse = CUTS[dataset]
    sc  = StandardScaler(); sc.fit(v[:te])
    d   = sc.transform(v).astype('float32')
    kw  = dict(batch_size=bs, num_workers=0)
    return (DataLoader(ETTDataset(d[:te],sl,pl),shuffle=True,drop_last=True,**kw),
            DataLoader(ETTDataset(d[te-sl:ve],sl,pl),**kw),
            DataLoader(ETTDataset(d[ve-sl:tse],sl,pl),**kw))


def run_one(model, tr, va, te, epochs=20, patience=8, lr=1e-3):
    model = model.to(DEVICE)
    opt  = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, state, stale = float('inf'), None, 0
    for _ in range(epochs):
        model.train()
        for x,y in tr:
            opt.zero_grad()
            F.mse_loss(model(x.to(DEVICE)),y.to(DEVICE)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([F.mse_loss(model(x.to(DEVICE)),y.to(DEVICE)).item()
                                 for x,y in va]))
        if vl < best: best=vl; state={k:v.clone() for k,v in model.state_dict().items()}; stale=0
        else:
            stale+=1
            if stale>=patience: break
    model.load_state_dict(state); model.eval()
    ps,ts=[],[]
    with torch.no_grad():
        for x,y in te: ps.append(model(x.to(DEVICE)).cpu()); ts.append(y)
    p=torch.cat(ps); t=torch.cat(ts)
    return F.mse_loss(p,t).item(), (p-t).abs().mean().item()


SEEDS   = [1000, 2000, 3000]          # 3 seeds for CPU feasibility
HORIZONS = [96, 192, 336, 720]
DATASETS = ["ETTh1", "ETTh2"]
SEQ_LENS = [96, 336]

records = []
t_total = time.time()

for dataset in DATASETS:
    for sl in SEQ_LENS:
        for pl in HORIZONS:
            print(f'\n{"="*60}')
            print(f' {dataset}  L={sl}  H={pl}')
            print(f'{"="*60}')
            try:
                tr, va, te = load(dataset, sl, pl)
            except Exception as e:
                print(f'  SKIP: {e}'); continue

            configs = [
                ('NLinear',       lambda: NLinear(sl, pl)),
                ('DLinear',       lambda: DLinear(sl, pl)),
                ('WD-KAN-v5',     lambda: WD_KAN_v5(seq_len=sl, pred_len=pl,
                                                      wavelet_type='morlet',
                                                      alpha_init=0.01)),
            ]

            for mname, mk in configs:
                seed_mse, seed_mae = [], []
                t0 = time.time()
                for seed in SEEDS:
                    torch.manual_seed(seed); np.random.seed(seed)
                    try:
                        m = mk()
                        mse, mae = run_one(m, tr, va, te)
                        seed_mse.append(mse); seed_mae.append(mae)
                    except Exception as e:
                        print(f'  {mname} seed={seed} FAIL: {e}')
                if seed_mse:
                    params = mk().n_params()
                    r = dict(dataset=dataset, L=sl, H=pl, model=mname,
                             mse_mean=float(np.mean(seed_mse)),
                             mse_std =float(np.std(seed_mse)),
                             mae_mean=float(np.mean(seed_mae)),
                             mae_std =float(np.std(seed_mae)),
                             n_seeds=len(seed_mse), params=params)
                    records.append(r)
                    t_el = time.time()-t0
                    print(f'  {mname:<18} MSE={r["mse_mean"]:.6f}±{r["mse_std"]:.5f}'
                          f'  MAE={r["mae_mean"]:.6f}  t={t_el:.0f}s')

# Save
df = pd.DataFrame(records)
out = 'results/full_benchmark_v5.csv'
import os; os.makedirs('results', exist_ok=True)
df.to_csv(out, index=False); print(f'\nSaved: {out}')

print(f'\n\n{"="*75}\nFULL RESULTS\n{"="*75}')
for dataset in DATASETS:
    for pl in HORIZONS:
        print(f'\n{dataset}  H={pl}')
        print(f'{"Model":<20} {"L":>5} {"MSE":>10} {"±":>7} {"MAE":>10}')
        print('-'*55)
        sub = df[(df.dataset==dataset)&(df.H==pl)].sort_values(['L','mse_mean'])
        for _, row in sub.iterrows():
            flag = ' ◄' if 'v5' in row.model else ''
            print(f"{row.model:<20} {row.L:>5} {row.mse_mean:>10.6f}"
                  f" {row.mse_std:>7.5f} {row.mae_mean:>10.6f}{flag}")

# Win rate
print(f'\n{"="*55}\nWIN RATE vs NLinear\n{"="*55}')
wins=losses=ties=0
for dataset in DATASETS:
    for sl in SEQ_LENS:
        for pl in HORIZONS:
            v5_row = df[(df.dataset==dataset)&(df.L==sl)&(df.H==pl)&(df.model=='WD-KAN-v5')]
            nl_row = df[(df.dataset==dataset)&(df.L==sl)&(df.H==pl)&(df.model=='NLinear')]
            if v5_row.empty or nl_row.empty: continue
            diff = v5_row.iloc[0].mse_mean - nl_row.iloc[0].mse_mean
            if diff < -1e-5: wins+=1; result='WIN ✅'
            elif diff > 1e-5: losses+=1; result='LOSE ❌'
            else: ties+=1; result='TIE'
            print(f'  {dataset} L={sl:3d} H={pl:3d}: {result}  diff={diff:+.6f}')

total = wins+losses+ties
print(f'\nWin rate: {wins}/{total} ({100*wins/total:.0f}%)')
print(f'Total time: {(time.time()-t_total)/60:.1f} min')
