import requests
from bs4 import BeautifulSoup
import json
import re

url = "https://data.mendeley.com/datasets/98f4z3f8tx/2"
headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

print(f"Fetching Mendeley dataset: {url}")
r = requests.get(url, headers=headers, timeout=15)
print("Status:", r.status_code)

if r.status_code == 200:
    soup = BeautifulSoup(r.text, "html.parser")
    # look for metadata and files
    title = soup.find("h1")
    print("Title:", title.get_text(strip=True) if title else "No title")
    
    # Check for download links or files
    files = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        text = a.get_text(strip=True)
        if any(ext in href.lower() or ext in text.lower() for ext in [".csv", ".xlsx", ".zip", ".mat", ".pdf", "download"]):
            files.append({"text": text, "href": href})
    print(f"Found {len(files)} file/download links:")
    for f in files[:10]:
        print("  ", f)
        
    # Check description
    desc = soup.find(class_=re.compile(r"description|abstract|content"))
    if desc:
        print("\nDescription snippet:\n", desc.get_text(strip=True)[:600])
        
    with open("data/discovered/mendeley_98f4z3f8tx_page.html", "w", encoding="utf-8") as out:
        out.write(r.text)
