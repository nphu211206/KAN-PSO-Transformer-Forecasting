import requests
from bs4 import BeautifulSoup
import re

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# Check /datasets query params
for url in [
    "https://ieee-dataport.org/datasets?search_api_views_fulltext=transformer",
    "https://ieee-dataport.org/datasets?search=transformer",
    "https://ieee-dataport.org/datasets?title=transformer",
    "https://ieee-dataport.org/datasets?combine=transformer"
]:
    r = requests.get(url, headers=headers, timeout=15)
    print(f"\nURL: {url} -> Status: {r.status_code}")
    soup = BeautifulSoup(r.text, "html.parser")
    # find links matching dataset paths
    links = soup.find_all("a", href=re.compile(r"/documents/|/open-access/|/dataset/"))
    print(f"Found {len(links)} dataset links")
    for l in links[:10]:
        print("  ", l.get_text(strip=True), "->", l.get("href"))
