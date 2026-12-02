import requests
import json
import os

records = [
    23654093,  # six-point cascaded fibre Bragg grating array for transformer hot-spot monitoring
    12509999,  # Ildar-Daminov Demand-response-coupled-with-DTR-of-transformers
    12509818,  # Ildar-Daminov Assessment_Dynamic_Thermal_Rating_of_Transformers
    10409577,  # Grey-box modeling for hot-spot temperature prediction of oil-immersed transformers
    18744721,  # Data Driven Model Agnostic Methodology for Transformers Top Oil Anomaly Detection
    1078309,   # Transformer Top-Oil Temperature Modeling and Simulation
    4133580,   # Top oil heat distribution pattern
    7944160,   # Impact of Power Transformer Oil-Temperature
]

out = {}
for r_id in records:
    url = f"https://zenodo.org/api/records/{r_id}"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            data = r.json()
            meta = data.get("metadata", {})
            files = data.get("files", [])
            print(f"\n=== RECORD {r_id} ===")
            print("Title:", meta.get("title"))
            print("DOI:", meta.get("doi"))
            print("Pub Date:", meta.get("publication_date"))
            desc = meta.get("description", "")
            print("Description snippet:", desc[:300].replace("\n", " "))
            print("Files:")
            file_info = []
            for f in files:
                fname = f.get("key") or f.get("filename")
                fsize = f.get("size")
                flink = f.get("links", {}).get("self")
                print(f"  - {fname} ({fsize} bytes) -> {flink}")
                file_info.append({"name": fname, "size": fsize, "link": flink})
            out[r_id] = {
                "title": meta.get("title"),
                "doi": meta.get("doi"),
                "pub_date": meta.get("publication_date"),
                "description": desc,
                "files": file_info
            }
        else:
            print(f"Record {r_id} status: {r.status_code}")
    except Exception as e:
        print(f"Error {r_id}: {e}")

with open("data/discovered/zenodo_target_records.json", "w") as f:
    json.dump(out, f, indent=2)
print("Saved zenodo_target_records.json")
