import requests
import json
import os
import pandas as pd
import zipfile
import io

os.makedirs("data/discovered/zenodo_hits", exist_ok=True)

targets = [
    {
        "id": 17085011,
        "name": "Greek Substation Transformer",
        "files": ["temperatures_greek_substation.csv"]
    },
    {
        "id": 17223516,
        "name": "Barug Clamping Force & Sensors",
        "files": ["Barug2025_sensordata.csv", "Barug2025_calculated.csv"]
    },
    {
        "id": 20927130,
        "name": "STREAM Project Slovenian Pilot",
        "files": ["control_measurements_P_2025.csv", "control_measurements_Q_2025.csv"]
    },
    {
        "id": 6830724,
        "name": "Yinxiao Li DTR",
        "files": ["Yinxiao-Li/DTR-v1.0.1.zip"]
    },
    {
        "id": 22904790,
        "name": "Transformer Telemetry Integrity Audit",
        "files": ["MohamedMehery/transformer-telemetry-integrity-audit-v0.1.0.zip"]
    }
]

eval_summary = {}

for t in targets:
    rec_id = t["id"]
    print(f"\n==================== RECORD {rec_id}: {t['name']} ====================")
    meta_url = f"https://zenodo.org/api/records/{rec_id}"
    r_meta = requests.get(meta_url, timeout=15)
    if r_meta.status_code != 200:
        print("Failed to fetch meta:", r_meta.status_code)
        continue
    meta_data = r_meta.json()
    desc = meta_data.get("metadata", {}).get("description", "")
    title = meta_data.get("metadata", {}).get("title", "")
    doi = meta_data.get("metadata", {}).get("doi", "")
    pub_date = meta_data.get("metadata", {}).get("publication_date", "")
    files_list = meta_data.get("files", [])
    
    print(f"Title: {title}")
    print(f"DOI: {doi}")
    print(f"Pub Date: {pub_date}")
    print(f"Description snippet: {desc[:350].replace('\n', ' ')}")
    
    rec_files_info = {}
    for f in files_list:
        fname = f.get("key") or f.get("filename")
        flink = f.get("links", {}).get("self")
        fsize = f.get("size")
        print(f"  File: {fname} ({fsize} bytes)")
        
        # Download and inspect if in target files or small
        if fname in t["files"] or fsize < 30_000_000:
            dest_file = os.path.join("data/discovered/zenodo_hits", f"{rec_id}_{os.path.basename(fname)}")
            if not os.path.exists(dest_file):
                print(f"    Downloading {fname}...")
                r_dl = requests.get(flink, timeout=60)
                if r_dl.status_code == 200:
                    with open(dest_file, "wb") as df:
                        df.write(r_dl.content)
            
            # Inspect file
            if os.path.exists(dest_file):
                if dest_file.endswith(".csv"):
                    try:
                        df = pd.read_csv(dest_file, nrows=100)
                        print(f"    CSV Shape (preview): {df.shape}")
                        print(f"    Columns: {list(df.columns)}")
                        print(f"    Head 3 rows:\n{df.head(3)}")
                        rec_files_info[fname] = {
                            "type": "csv",
                            "columns": list(df.columns),
                            "sample": df.head(3).to_dict(orient="records")
                        }
                    except Exception as e:
                        print("    CSV error:", e)
                elif dest_file.endswith(".zip"):
                    try:
                        with zipfile.ZipFile(dest_file) as z:
                            nl = z.namelist()
                            print(f"    ZIP contents ({len(nl)} files): {nl[:10]}")
                            rec_files_info[fname] = {"type": "zip", "files": nl[:20]}
                    except Exception as e:
                        print("    ZIP error:", e)
    
    eval_summary[rec_id] = {
        "title": title,
        "doi": doi,
        "pub_date": pub_date,
        "url": f"https://zenodo.org/records/{rec_id}",
        "description": desc,
        "files_inspected": rec_files_info
    }

with open("data/discovered/zenodo_top_hits_inspection.json", "w") as f:
    json.dump(eval_summary, f, indent=2)
print("\nDone downloading and evaluating top Zenodo hits.")
