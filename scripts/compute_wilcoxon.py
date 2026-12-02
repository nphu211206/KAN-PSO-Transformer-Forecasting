import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np
from pipeline.stats_suite import exact_wilcoxon_signed_rank_test, holm_wilcoxon_test

df = pd.read_csv('results/kaggle_runs/results_benchmark.csv')

# Compare pso_tcwavkan vs each baseline
all_models = df['model'].unique().tolist()
pso_key = 'pso_tcwavkan'

pso_series = df[df['model'] == pso_key].set_index(['dataset', 'horizon', 'seed'])['mse']

raw_results = []
for bm in all_models:
    if bm == pso_key:
        continue
    m_series = df[df['model'] == bm].set_index(['dataset', 'horizon', 'seed'])['mse']
    common = pso_series.index.intersection(m_series.index)
    base_vals = pso_series.loc[common].values
    comp_vals = m_series.loc[common].values
    w_res = exact_wilcoxon_signed_rank_test(comp_vals, base_vals)
    w_cnt = int(np.sum(base_vals < comp_vals))
    d_cnt = int(np.sum(np.isclose(base_vals, comp_vals)))
    l_cnt = int(np.sum(base_vals > comp_vals))
    raw_results.append({
        'model': bm,
        'n': len(common),
        'w_stat': w_res['w_stat'],
        'w_plus': w_res['w_plus'],
        'w_minus': w_res['w_minus'],
        'p_raw': w_res['p_exact'],
        'wdl': f"{w_cnt} / {d_cnt} / {l_cnt}",
    })

# Apply Holm-Bonferroni correction
m_tests = len(raw_results)
sorted_order = sorted(range(m_tests), key=lambda idx: raw_results[idx]['p_raw'])
cum_max = 0.0
for rank_idx, orig_idx in enumerate(sorted_order):
    multiplier = m_tests - rank_idx
    adj_p = min(1.0, float(raw_results[orig_idx]['p_raw'] * multiplier))
    cum_max = max(cum_max, adj_p)
    raw_results[orig_idx]['p_holm'] = cum_max
    raw_results[orig_idx]['decision'] = "Reject H0" if cum_max < 0.05 else "Fail to reject H0"

print(f"{'Comparator':<18} | {'N':<3} | {'W+':<6} | {'W-':<6} | {'Raw p':<9} | {'Holm p_adj':<10} | {'Decision':<18} | {'W/D/L'}")
print("-" * 85)
for r in raw_results:
    print(f"{r['model']:<18} | {r['n']:<3} | {r['w_plus']:<6.1f} | {r['w_minus']:<6.1f} | {r['p_raw']:<9.5f} | {r['p_holm']:<10.5f} | {r['decision']:<18} | {r['wdl']}")
