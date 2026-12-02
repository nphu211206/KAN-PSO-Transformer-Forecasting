import requests
import zipfile
import io
import os
import glob
import pandas as pd

# Download Zenodo 23654093: Fiber Bragg Grating for transformer hot-spot monitoring
print("\n--- Downloading Zenodo 23654093 ---")
url_fbg = "https://zenodo.org/api/records/23654093/files/Supplementary_Code_and_Data.zip/content"
dest_fbg = "data/discovered/zenodo_23654093"
os.makedirs(dest_fbg, exist_ok=True)
try:
    r = requests.get(url_fbg, timeout=30)
    if r.status_code == 200:
        z = zipfile.ZipFile(io.BytesIO(r.content))
        z.extractall(dest_fbg)
        print(f"Extracted {len(z.namelist())} files into {dest_fbg}:")
        for n in z.namelist()[:10]:
            print(f"  {n}")
    else:
        print(f"Failed download: status {r.status_code}")
except Exception as e:
    print(f"Error downloading 23654093: {e}")

# Download Zenodo 12509818: Ildar Daminov Assessment DTR
print("\n--- Downloading Zenodo 12509818 ---")
url_daminov = "https://zenodo.org/api/records/12509818/files/Ildar-Daminov/Assessment_Dynamic_Thermal_Rating_of_Transformers-1.0.0.zip/content"
dest_daminov = "data/discovered/zenodo_12509818"
os.makedirs(dest_daminov, exist_ok=True)
try:
    r = requests.get(url_daminov, timeout=30)
    if r.status_code == 200:
        z = zipfile.ZipFile(io.BytesIO(r.content))
        z.extractall(dest_daminov)
        print(f"Extracted {len(z.namelist())} files into {dest_daminov}:")
        for n in z.namelist()[:15]:
            print(f"  {n}")
    else:
        print(f"Failed download: status {r.status_code}")
except Exception as e:
    print(f"Error downloading 12509818: {e}")
