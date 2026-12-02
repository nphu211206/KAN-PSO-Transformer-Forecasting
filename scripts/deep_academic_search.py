import requests
import json
from bs4 import BeautifulSoup
import re

def search_ieee_dataport(keywords):
    print(f"\n--- IEEE DataPort Search: {keywords} ---")
    url = f"https://ieee-dataport.org/search/datasets?search_api_views_fulltext={requests.utils.quote(keywords)}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"
    }
    try:
        r = requests.get(url, headers=headers, timeout=15)
        print(f"Status: {r.status_code}")
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, "html.parser")
            results = []
            # look for search result items
            views_rows = soup.find_all("div", class_=re.compile(r"views-row|search-result"))
            if not views_rows:
                # search for links inside content
                links = soup.find_all("a", href=re.compile(r"/(documents|open-access)/"))
                for link in links:
                    title = link.get_text(strip=True)
                    href = link.get("href")
                    if title and href and len(title) > 5:
                        results.append({"title": title, "url": "https://ieee-dataport.org" + href if href.startswith("/") else href})
            else:
                for row in views_rows:
                    title_elem = row.find(["h2", "h3", "h4", "a"])
                    desc_elem = row.find(["p", "div", "span"], class_=re.compile(r"field|summary|body"))
                    if title_elem:
                        t = title_elem.get_text(strip=True)
                        link = title_elem.get("href") or (title_elem.find("a") and title_elem.find("a").get("href"))
                        desc = desc_elem.get_text(strip=True) if desc_elem else ""
                        results.append({"title": t, "url": link, "desc": desc[:200]})
            print(f"Found {len(results)} items")
            for item in results[:10]:
                print(f"  * {item.get('title')} -> {item.get('url')}")
            return results
    except Exception as e:
        print(f"Error: {e}")
    return []

def search_mendeley(query, limit=20):
    print(f"\n--- Mendeley Data Search: {query} ---")
    url = f"https://data.mendeley.com/api/research-data/v2/datasets?query={requests.utils.quote(query)}&limit={limit}"
    headers = {"Accept": "application/json"}
    try:
        r = requests.get(url, headers=headers, timeout=15)
        print(f"Status: {r.status_code}")
        if r.status_code == 200:
            data = r.json()
            items = data.get("results", []) or data.get("items", []) or (data if isinstance(data, list) else [])
            print(f"Found {len(items)} items")
            res = []
            for item in items:
                title = item.get("name") or item.get("title")
                doi = item.get("doi", {}).get("id") if isinstance(item.get("doi"), dict) else item.get("doi")
                url_m = item.get("containerUrl") or f"https://data.mendeley.com/datasets/{item.get('id')}"
                desc = (item.get("description") or "")[:200].replace("\n", " ")
                res.append({"title": title, "doi": doi, "url": url_m, "desc": desc})
                print(f"  * [{doi}] {title}")
                print(f"    URL: {url_m}")
            return res
    except Exception as e:
        print(f"Error: {e}")
    return []

def search_zenodo_filtered(query, size=15):
    print(f"\n--- Zenodo Filtered: {query} ---")
    url = f"https://zenodo.org/api/records?q={requests.utils.quote(query)}&size={size}&sort=mostrecent"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            hits = r.json().get("hits", {}).get("hits", [])
            print(f"Hits: {len(hits)}")
            res = []
            for h in hits:
                meta = h.get("metadata", {})
                rec_id = h.get("id")
                title = meta.get("title")
                doi = h.get("doi")
                pub_date = meta.get("publication_date")
                files = [f.get("key") or f.get("filename") for f in h.get("files", [])]
                res.append({"id": rec_id, "title": title, "doi": doi, "pub_date": pub_date, "files": files})
                print(f"  * [{rec_id}] {title} ({pub_date}) DOI: {doi}")
                print(f"    Files: {files[:5]}")
            return res
    except Exception as e:
        print(f"Zenodo error: {e}")
    return []

def search_figshare_fixed(query, limit=15):
    print(f"\n--- Figshare Fixed: {query} ---")
    url = "https://api.figshare.com/v2/articles/search"
    payload = {
        "search_for": query,
        "page_size": limit,
        "order": "published_date"
    }
    try:
        r = requests.post(url, json=payload, timeout=15)
        if r.status_code == 200:
            items = r.json()
            print(f"Items: {len(items)}")
            res = []
            for item in items:
                title = item.get("title")
                art_id = item.get("id")
                doi = item.get("doi")
                url_item = item.get("url_public_html")
                pub_date = item.get("published_date")
                res.append({"id": art_id, "title": title, "doi": doi, "url": url_item, "pub_date": pub_date})
                print(f"  * [{art_id}] {title} ({pub_date}) DOI: {doi}")
            return res
    except Exception as e:
        print(f"Figshare error: {e}")
    return []

if __name__ == "__main__":
    # IEEE DataPort
    idp1 = search_ieee_dataport("power transformer")
    idp2 = search_ieee_dataport("transformer temperature")
    idp3 = search_ieee_dataport("oil transformer")

    # Mendeley
    m1 = search_mendeley("power transformer temperature")
    m2 = search_mendeley("transformer oil temperature")
    m3 = search_mendeley("dynamic thermal rating transformer")

    # Zenodo
    z1 = search_zenodo_filtered('title:"transformer" AND ("temperature" OR "thermal" OR "top oil" OR "oil")', size=15)
    z2 = search_zenodo_filtered('"top oil temperature" AND transformer', size=15)
    z3 = search_zenodo_filtered('"hot spot temperature" AND transformer', size=15)

    # Figshare
    f1 = search_figshare_fixed("transformer top oil temperature")
    f2 = search_figshare_fixed("transformer dynamic thermal rating")

    with open("data/discovered/deep_academic_search.json", "w") as f:
        json.dump({
            "ieee_dataport": idp1 + idp2 + idp3,
            "mendeley": m1 + m2 + m3,
            "zenodo": z1 + z2 + z3,
            "figshare": f1 + f2
        }, f, indent=2)
    print("Done deep search.")
