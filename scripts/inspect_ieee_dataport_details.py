import requests
from bs4 import BeautifulSoup
import json
import re

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

target_urls = [
    "https://ieee-dataport.org/documents/single-phase-two-core-column-transformer-temperature-test-data",
    "https://ieee-dataport.org/documents/information-structure-and-dimensions-onan-transformer",
    "https://ieee-dataport.org/documents/50-mva-single-phase-power-transformer-design-data-and-measurements",
    "https://ieee-dataport.org/documents/evaluation-dynamic-thermal-ratings-load-accommodation-power-distribution-networks",
    "https://ieee-dataport.org/documents/dissolved-gas-data-transformer-oil-fault-diagnosis-power-transformers-membership-degree",
    "https://ieee-dataport.org/documents/power-transformer-mechanical-fault-vibration-and-current-dataset"
]

results = {}
for url in target_urls:
    slug = url.split("/")[-1]
    print(f"\n================ Fetching: {slug} ================")
    try:
        r = requests.get(url, headers=headers, timeout=15)
        print("Status:", r.status_code)
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, "html.parser")
            h1 = soup.find("h1")
            title = h1.get_text(strip=True) if h1 else slug
            
            # Find DOI
            doi_match = re.search(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", r.text)
            doi = doi_match.group(0) if doi_match else None
            
            # Find author
            author_elem = soup.find(class_=re.compile(r"author|field-name-field-authors|submitted"))
            author = author_elem.get_text(strip=True) if author_elem else None
            
            # Find description/abstract
            desc_elem = soup.find(class_=re.compile(r"field-name-body|description|content-body"))
            desc = desc_elem.get_text(strip=True) if desc_elem else ""
            
            # Find files / download links
            files = []
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if any(ext in href.lower() for ext in [".csv", ".zip", ".xlsx", ".mat", ".pdf", ".txt", ".tar", ".gz"]):
                    files.append({"text": a.get_text(strip=True), "href": href})
            
            # Check access type
            is_open_access = "open-access" in url.lower() or "open access" in r.text.lower()
            
            print(f"Title: {title}")
            print(f"DOI: {doi}")
            print(f"Author: {author}")
            print(f"Open Access: {is_open_access}")
            print(f"Description snippet: {desc[:300]}")
            print(f"Files found: {len(files)}")
            for f in files[:5]:
                print(f"  - {f['text']} -> {f['href']}")
                
            results[slug] = {
                "title": title,
                "url": url,
                "doi": doi,
                "author": author,
                "is_open_access": is_open_access,
                "description": desc,
                "files": files
            }
    except Exception as e:
        print(f"Error fetching {url}: {e}")

with open("data/discovered/ieee_dataport_detailed_inspections.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved detailed inspections to data/discovered/ieee_dataport_detailed_inspections.json")
