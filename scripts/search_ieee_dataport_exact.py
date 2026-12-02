import requests
from bs4 import BeautifulSoup
import json
import re

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def query_ieee_dataport(term):
    print(f"\n================ IEEE DataPort: '{term}' ================")
    url = f"https://ieee-dataport.org/datasets?search_api_fulltext={requests.utils.quote(term)}"
    r = requests.get(url, headers=headers, timeout=15)
    print("Status:", r.status_code)
    soup = BeautifulSoup(r.text, "html.parser")
    
    # In Drupal views, search results are often in views-row or inside .view-content
    results = []
    view_content = soup.find("div", class_=re.compile(r"view-content"))
    if view_content:
        # Each item
        items = view_content.find_all("div", class_=re.compile(r"views-row"))
        for it in items:
            title_tag = it.find(["h2", "h3", "h4", "a"])
            title = title_tag.get_text(strip=True) if title_tag else ""
            link_tag = it.find("a", href=True)
            link = "https://ieee-dataport.org" + link_tag["href"] if link_tag and link_tag["href"].startswith("/") else (link_tag["href"] if link_tag else "")
            body_tag = it.find("div", class_=re.compile(r"body|field-name-field-description|field-content"))
            body = body_tag.get_text(strip=True) if body_tag else ""
            results.append({"title": title, "link": link, "snippet": body[:250]})
            print(f"- {title}")
            print(f"  Link: {link}")
            if body:
                print(f"  Snippet: {body[:150]}...")
    else:
        print("No view-content found")
    return results

terms = [
    "transformer",
    "power transformer",
    "distribution transformer",
    "transformer temperature",
    "top-oil",
    "oil temperature",
    "transformer thermal",
    "dynamic thermal rating"
]

all_res = {}
for t in terms:
    res = query_ieee_dataport(t)
    all_res[t] = res

with open("data/discovered/ieee_dataport_scraped.json", "w") as f:
    json.dump(all_res, f, indent=2)
print("\nSaved all results to data/discovered/ieee_dataport_scraped.json")
