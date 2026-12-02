import requests
import json

articles = [32457963, 34679334, 32485713, 31755271, 13403891]
for art_id in articles:
    url = f"https://api.figshare.com/v2/articles/{art_id}"
    try:
        r = requests.get(url, timeout=15)
        print(f"\n=== Figshare Article {art_id} ===")
        if r.status_code == 200:
            d = r.json()
            print("Title:", d.get("title"))
            print("DOI:", d.get("doi"))
            print("Pub Date:", d.get("published_date"))
            print("Defined Type:", d.get("defined_type_name"))
            print("Files count:", len(d.get("files", [])))
            for f in d.get("files", []):
                print(f"  - {f.get('name')} ({f.get('size')} bytes) -> {f.get('download_url')}")
            print("Description snippet:", (d.get("description") or "")[:300].replace("\n", " "))
        else:
            print("Status:", r.status_code)
    except Exception as e:
        print("Error:", e)
