import requests
import json
import time

# 1. Figshare Dataset Search (filtering by dataset type)
figshare_queries = [
    "transformer temperature",
    "power transformer",
    "distribution transformer",
    "transformer SCADA",
    "transformer oil",
    "dynamic thermal rating"
]

figshare_results = []
seen_fig_ids = set()

for q in figshare_queries:
    print(f"\nSearching Figshare (Datasets only): '{q}'...")
    url = "https://api.figshare.com/v2/articles/search"
    # item_type 3 is dataset
    payload = {
        "search_for": q,
        "item_types": [3],
        "page_size": 20,
        "order": "published_date"
    }
    try:
        r = requests.post(url, json=payload, timeout=15)
        if r.status_code == 200:
            items = r.json()
            print(f"  Got {len(items)} datasets")
            for it in items:
                art_id = it.get("id")
                if art_id in seen_fig_ids:
                    continue
                seen_fig_ids.add(art_id)
                figshare_results.append({
                    "id": art_id,
                    "title": it.get("title"),
                    "doi": it.get("doi"),
                    "url": it.get("url_public_html"),
                    "pub_date": it.get("published_date")
                })
                print(f"  [{art_id}] {it.get('title')} ({it.get('published_date')})")
        else:
            print(f"  Status: {r.status_code}")
    except Exception as e:
        print(f"  Error: {e}")
    time.sleep(0.5)

with open("data/discovered/figshare_harvested_datasets.json", "w") as f:
    json.dump(figshare_results, f, indent=2)

# 2. Harvard Dataverse Search
dataverse_queries = [
    '"power transformer"',
    '"distribution transformer"',
    '"transformer oil"',
    '"transformer SCADA"',
    '"transformer temperature"',
    'transformer "top-oil"',
    'transformer "dynamic thermal rating"'
]

dataverse_results = []
seen_dv_ids = set()

for q in dataverse_queries:
    print(f"\nSearching Harvard Dataverse: '{q}'...")
    url = f"https://dataverse.harvard.edu/api/search?q={requests.utils.quote(q)}&type=dataset&per_page=20"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            items = r.json().get("data", {}).get("items", [])
            print(f"  Got {len(items)} datasets")
            for it in items:
                gid = it.get("global_id")
                if gid in seen_dv_ids:
                    continue
                seen_dv_ids.add(gid)
                dataverse_results.append({
                    "global_id": gid,
                    "name": it.get("name"),
                    "url": it.get("url"),
                    "pub_date": it.get("published_at"),
                    "description": it.get("description", "")[:300].replace("\n", " ")
                })
                print(f"  [{gid}] {it.get('name')}")
        else:
            print(f"  Status: {r.status_code}")
    except Exception as e:
        print(f"  Error: {e}")
    time.sleep(0.5)

with open("data/discovered/dataverse_harvested_datasets.json", "w") as f:
    json.dump(dataverse_results, f, indent=2)

print("\nDone Figshare and Dataverse harvesting.")
