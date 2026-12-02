import requests
from bs4 import BeautifulSoup
import json
import time

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def get_page_datasets(query, page=0):
    url = f"https://ieee-dataport.org/datasets?search_api_fulltext={requests.utils.quote(query)}&page={page}"
    r = requests.get(url, headers=headers, timeout=15)
    if r.status_code != 200:
        return []
    soup = BeautifulSoup(r.text, "html.parser")
    items = []
    for a in soup.find_all("article"):
        link_elem = a.find("a", href=True)
        if not link_elem:
            continue
        href = link_elem["href"]
        if not ("/documents/" in href or "/open-access/" in href):
            continue
        title = link_elem.get_text(strip=True)
        full_url = "https://ieee-dataport.org" + href if href.startswith("/") else href
        # get any snippet/date/author if available in article
        snippet = a.get_text(separator=" ", strip=True)
        items.append({"title": title, "url": full_url, "snippet": snippet[:300]})
    return items

all_ieee_datasets = {}
for q in ["transformer", "transformer temperature", "power transformer", "distribution transformer", "top oil", "dynamic thermal rating"]:
    print(f"\nSearching IEEE DataPort for '{q}'...")
    for page in range(3): # check pages 0, 1, 2
        items = get_page_datasets(q, page=page)
        print(f"  Page {page}: found {len(items)} datasets")
        for it in items:
            all_ieee_datasets[it["url"]] = it
        if len(items) == 0:
            break
        time.sleep(0.5)

print(f"\nTotal unique IEEE DataPort datasets found: {len(all_ieee_datasets)}")
with open("data/discovered/all_ieee_dataport_datasets.json", "w") as f:
    json.dump(all_ieee_datasets, f, indent=2)

for url, item in all_ieee_datasets.items():
    print(f"- {item['title']} -> {url}")
