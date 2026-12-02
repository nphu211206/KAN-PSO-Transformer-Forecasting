import os
import pandas as pd
import json

files = [
    'sample_ETTh1.csv',
    'sample_transformer_overview.csv',
    'sample_transformer_CurrentVoltage.csv',
    'sample_transformer_TotalPower.csv'
]

results = {}
for fname in files:
    path = os.path.join('data/discovered', fname)
    df = pd.read_csv(path)
    res = {
        'filename': fname,
        'rows_sampled': len(df),
        'columns': list(df.columns),
        'dtypes': {col: str(df[col].dtype) for col in df.columns},
        'null_counts': {col: int(df[col].isnull().sum()) for col in df.columns},
        'summary': df.describe().to_dict()
    }
    results[fname] = res
    print(f"=== {fname} ===")
    print(f"Columns: {list(df.columns)}")
    print(f"Shape: {df.shape}")
    print(df.head(3))
    print()

with open('data/discovered/schema_inspection.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)
print("Schema inspection saved to data/discovered/schema_inspection.json")
