import pandas as pd
import scipy.io as sio
import os
import json

print("\n=== EVALUATING ZENODO 23654093 (Fiber Bragg Grating Array) ===")
# Inspect CSVs in zenodo_23654093
fbg_dir = "data/discovered/zenodo_23654093/data"
for f in os.listdir(fbg_dir):
    fpath = os.path.join(fbg_dir, f)
    print(f"\nFile: {f}")
    if f.endswith(".csv"):
        df = pd.read_csv(fpath)
        print("Shape:", df.shape)
        print("Columns:", list(df.columns))
        print("Head:\n", df.head(3))
    elif f.endswith(".json"):
        with open(fpath) as jf:
            jdata = json.load(jf)
            print("Keys:", list(jdata.keys()) if isinstance(jdata, dict) else len(jdata))

print("\n=== EVALUATING ZENODO 12509818 (Ildar Daminov Assessment DTR) ===")
# Inspect MAT files in zenodo_12509818
dam_dir = "data/discovered/zenodo_12509818/Ildar-Daminov-Assessment_Dynamic_Thermal_Rating_of_Transformers-a7597ae"
readme_path = os.path.join(dam_dir, "README.md")
if os.path.exists(readme_path):
    with open(readme_path, encoding="utf-8", errors="ignore") as rf:
        print("README:\n", rf.read()[:1000])

for f in os.listdir(dam_dir):
    if f.endswith(".mat"):
        fpath = os.path.join(dam_dir, f)
        mat = sio.loadmat(fpath)
        keys = [k for k in mat.keys() if not k.startswith("__")]
        print(f"\nMAT file: {f} -> Keys: {keys}")
        for k in keys:
            val = mat[k]
            print(f"  {k}: shape {getattr(val, 'shape', None)}, dtype {getattr(val, 'dtype', None)}")
            if hasattr(val, 'shape') and len(val.shape) <= 2 and (val.shape[0] < 5 or val.shape[1] < 5):
                print(f"  Sample: {val[:3]}")

# Also check ONAF_transformer.m to see how TOT/HST were generated or calculated
m_path = os.path.join(dam_dir, "ONAF_transformer.m")
if os.path.exists(m_path):
    with open(m_path, encoding="utf-8", errors="ignore") as mf:
        print("\nONAF_transformer.m snippet:\n", mf.read()[:1000])
