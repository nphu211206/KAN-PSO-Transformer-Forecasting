import pandas as pd
import numpy as np

# Load benchmark results
df = pd.read_csv('results/kaggle_runs/results_benchmark.csv')

# Verify length and uniqueness
assert len(df) == 395
assert not df.duplicated(subset=['dataset', 'model', 'lookback', 'horizon', 'seed']).any()

models = [
    'pso_tcwavkan',
    'no_pso',
    'random_search',
    'dlinear',
    'nlinear',
    'patchtst',
    'itransformer',
    'moderntcn',
    'fedformer',
    'timekan',
    'thermal_ode',
]

model_display_names = {
    'pso_tcwavkan': 'PSO-TCWavKAN',
    'no_pso': 'TCWavKAN (w/o PSO)',
    'random_search': 'TCWavKAN (Rand. Init)',
    'dlinear': 'DLinear',
    'nlinear': 'NLinear',
    'patchtst': 'PatchTST',
    'itransformer': 'iTransformer',
    'moderntcn': 'ModernTCN',
    'fedformer': 'FEDformer',
    'timekan': 'TimeKAN',
    'thermal_ode': 'ThermalODE',
}

horizons = [96, 192, 336, 720]

def analyze_dataset(dataset_name):
    print(f"\n==================== {dataset_name} ====================")
    sub_df = df[df['dataset'] == dataset_name]
    
    # Aggregation
    agg = sub_df.groupby(['horizon', 'model']).agg(
        mse_mean=('mse', 'mean'),
        mse_std=('mse', lambda x: np.std(x, ddof=1) if len(x) > 1 else 0.0),
        mae_mean=('mae', 'mean'),
        mae_std=('mae', lambda x: np.std(x, ddof=1) if len(x) > 1 else 0.0),
        count=('seed', 'count')
    ).reset_index()

    for h in horizons:
        print(f"\n--- Horizon H={h} ---")
        h_df = agg[agg['horizon'] == h].sort_values('mse_mean')
        for idx, row in h_df.iterrows():
            m = row['model']
            cnt = row['count']
            print(f"{model_display_names.get(m, m):<24}: MSE = {row['mse_mean']:.4f} +/- {row['mse_std']:.4f} | MAE = {row['mae_mean']:.4f} +/- {row['mae_std']:.4f} (n={cnt})")

analyze_dataset('ETTh1')
analyze_dataset('ETTh2')
