import requests
import json
import time

queries = [
    'transformer SCADA',
    'power transformer dataset',
    'transformer temperature dataset',
    'transformer "top oil"',
    'transformer "hot spot"',
    'transformer telemetry',
    'distribution transformer monitoring',
    'substation transformer dataset',
    'transformer thermal monitoring',
    '"dynamic thermal rating" transformer'
]

seen_ids = set()
harvested = []

data_extensions = ('.csv', '.xlsx', '.xls', '.mat', '.h5', '.hdf5', '.parquet', '.zip', '.tar.gz', '.tgz', '.npz', '.dat')

for q in queries:
    print(f"\nSearching Zenodo: '{q}'...")
    url = f"https://zenodo.org/api/records?q={requests.utils.quote(q)}&size=30&sort=bestmatch"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            hits = r.json().get("hits", {}).get("hits", [])
            print(f"  Got {len(hits)} hits")
            for h in hits:
                rec_id = h.get("id")
                if rec_id in seen_ids:
                    continue
                seen_ids.add(rec_id)
                meta = h.get("metadata", {})
                title = meta.get("title", "")
                files = h.get("files", [])
                
                # Check file extensions
                data_files = [f for f in files if (f.get("key") or f.get("filename", "")).lower().endswith(data_extensions)]
                pdf_files = [f for f in files if (f.get("key") or f.get("filename", "")).lower().endswith('.pdf')]
                
                if data_files:
                    rec_entry = {
                        "id": rec_id,
                        "title": title,
                        "doi": meta.get("doi"),
                        "pub_date": meta.get("publication_date"),
                        "data_files": [{"name": f.get("key") or f.get("filename"), "size": f.get("size"), "link": f.get("links", {}).get("self")} for f in data_files],
                        "pdf_files": [f.get("key") or f.get("filename") for f in pdf_files],
                        "description": meta.get("description", "")[:400].replace("\n", " "),
                        "url": f"https://zenodo.org/records/{rec_id}"
                    }
                    harvested.append(rec_entry)
                    print(f"  [DATASET FOUND: {rec_id}] {title}")
                    print(f"    Files: {[f['name'] for f in rec_entry['data_files']]}")
        else:
            print(f"  Status: {r.status_code}")
    except Exception as e:
        print(f"  Error: {e}")
    time.sleep(0.5)

print(f"\nTotal datasets with data files harvested from Zenodo: {len(harvested)}")
with open("data/discovered/zenodo_harvested_datasets.json", "w") as f:
    json.dump(harvested, f, indent=2)

for h in harvested:
    print(f"\nID: {h['id']} | DOI: {h['doi']} | Date: {h['pub_date']}")
    print(f"Title: {h['title']}")
    print(f"Data files: {[f['name'] for f in h['data_files']]}")
