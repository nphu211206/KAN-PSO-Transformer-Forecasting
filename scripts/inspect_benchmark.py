import pandas as pd
import numpy as np

df = pd.read_csv('results/kaggle_runs/results_benchmark.csv')
print(f"Total rows: {len(df)}")
print("Columns:", list(df.columns))
print("Datasets:", df['dataset'].unique().tolist())
print("Models:", df['model'].unique().tolist())
print("Horizons:", sorted(df['horizon'].unique().tolist()))
print("Lookbacks:", df['lookback'].unique().tolist())
print("Seeds:", sorted(df['seed'].unique().tolist()))

# Check counts per dataset and model
print("\n--- Counts per model on ETTh1 ---")
print(df[df['dataset'] == 'ETTh1'].groupby('model')['seed'].count())

print("\n--- Counts per model on ETTh2 ---")
print(df[df['dataset'] == 'ETTh2'].groupby('model')['seed'].count())
