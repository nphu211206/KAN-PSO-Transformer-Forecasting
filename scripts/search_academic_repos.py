import json
import urllib.parse
import requests

def search_zenodo(query, size=15):
    print(f"\n=== ZENODO: {query} ===")
    url = f"https://zenodo.org/api/records?q={urllib.parse.quote(query)}&size={size}&sort=bestmatch"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            data = r.json()
            hits = data.get("hits", {}).get("hits", [])
            print(f"Total hits: {data.get('hits', {}).get('total', 0)}")
            results = []
            for hit in hits:
                meta = hit.get("metadata", {})
                files = hit.get("files", [])
                doi = hit.get("doi")
                record_id = hit.get("id")
                title = meta.get("title")
                desc = meta.get("description", "")[:250].replace("\n", " ")
                pub_date = meta.get("publication_date")
                file_names = [f.get("key") or f.get("filename") for f in files]
                results.append({
                    "id": record_id,
                    "doi": doi,
                    "title": title,
                    "pub_date": pub_date,
                    "files": file_names,
                    "url": f"https://zenodo.org/records/{record_id}",
                    "desc_snippet": desc
                })
                print(f"[{record_id}] {title} ({pub_date}) DOI: {doi}")
                print(f"   Files: {file_names[:5]}")
            return results
        else:
            print(f"Error {r.status_code}: {r.text[:200]}")
    except Exception as e:
        print(f"Exception: {e}")
    return []

def search_dataverse(query, per_page=15):
    print(f"\n=== HARVARD DATAVERSE: {query} ===")
    url = f"https://dataverse.harvard.edu/api/search?q={urllib.parse.quote(query)}&type=dataset&per_page={per_page}"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            data = r.json().get("data", {})
            items = data.get("items", [])
            print(f"Total items: {data.get('total_count', 0)}")
            results = []
            for item in items:
                name = item.get("name")
                global_id = item.get("global_id")
                desc = item.get("description", "")[:200].replace("\n", " ")
                url_item = item.get("url")
                pub_date = item.get("published_at")
                results.append({
                    "name": name,
                    "global_id": global_id,
                    "url": url_item,
                    "pub_date": pub_date,
                    "desc_snippet": desc
                })
                print(f"[{global_id}] {name} ({pub_date})")
                print(f"   URL: {url_item}")
            return results
        else:
            print(f"Error {r.status_code}: {r.text[:200]}")
    except Exception as e:
        print(f"Exception: {e}")
    return []

def search_figshare(query, page_size=15):
    print(f"\n=== FIGSHARE: {query} ===")
    url = "https://api.figshare.com/v2/articles/search"
    payload = {
        "search_for": query,
        "page_size": page_size,
        "order": "relevance"
    }
    try:
        r = requests.post(url, json=payload, timeout=15)
        if r.status_code == 200:
            items = r.json()
            print(f"Returned items: {len(items)}")
            results = []
            for item in items:
                title = item.get("title")
                art_id = item.get("id")
                doi = item.get("doi")
                url_item = item.get("url_public_html")
                pub_date = item.get("published_date")
                results.append({
                    "id": art_id,
                    "title": title,
                    "doi": doi,
                    "url": url_item,
                    "pub_date": pub_date
                })
                print(f"[{art_id}] {title} ({pub_date}) DOI: {doi}")
                print(f"   URL: {url_item}")
            return results
        else:
            print(f"Error {r.status_code}: {r.text[:200]}")
    except Exception as e:
        print(f"Exception: {e}")
    return []

def search_dryad(query, limit=10):
    print(f"\n=== DRYAD: {query} ===")
    url = f"https://datadryad.org/api/v2/search?q={urllib.parse.quote(query)}&per_page={limit}"
    try:
        r = requests.get(url, headers={"Accept": "application/json"}, timeout=15)
        if r.status_code == 200:
            data = r.json()
            items = data.get("_embedded", {}).get("stash:datasets", [])
            print(f"Returned items: {len(items)}")
            results = []
            for item in items:
                title = item.get("title")
                identifier = item.get("identifier")
                results.append({"title": title, "identifier": identifier})
                print(f"[{identifier}] {title}")
            return results
        else:
            print(f"Error {r.status_code}: {r.text[:200]}")
    except Exception as e:
        print(f"Exception: {e}")
    return []

if __name__ == "__main__":
    queries = [
        "transformer oil temperature",
        "power transformer SCADA",
        "dynamic thermal rating transformer",
        "transformer top-oil temperature",
        "distribution transformer temperature"
    ]
    all_zenodo = {}
    for q in queries:
        res = search_zenodo(q, size=10)
        for r in res:
            all_zenodo[r["id"]] = r

    all_dataverse = {}
    for q in ["transformer temperature", "transformer oil temperature", "transformer SCADA"]:
        res = search_dataverse(q, per_page=10)
        for r in res:
            all_dataverse[r["global_id"]] = r

    all_figshare = {}
    for q in ["transformer oil temperature", "power transformer SCADA", "dynamic thermal rating transformer"]:
        res = search_figshare(q, page_size=10)
        for r in res:
            all_figshare[r["id"]] = r

    with open("data/discovered/zenodo_results.json", "w") as f:
        json.dump(all_zenodo, f, indent=2)
    with open("data/discovered/dataverse_results.json", "w") as f:
        json.dump(all_dataverse, f, indent=2)
    with open("data/discovered/figshare_results.json", "w") as f:
        json.dump(all_figshare, f, indent=2)
    print("\nSearch complete and saved.")
