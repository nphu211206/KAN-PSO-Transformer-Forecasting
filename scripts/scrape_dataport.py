import requests
from bs4 import BeautifulSoup
import re

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

r = requests.get("https://ieee-dataport.org/", headers=headers, timeout=15)
print("Status:", r.status_code)
soup = BeautifulSoup(r.text, "html.parser")
forms = soup.find_all("form")
print(f"Forms count: {len(forms)}")
for f in forms:
    print("Action:", f.get("action"))
    for inp in f.find_all(["input", "select"]):
        print("  Input:", inp.get("name"), inp.get("type"))

# Also let's try searching via the actual search form action or GET URL
# Often IEEE DataPort has /datasets or /competitions
for path in ["/datasets", "/open-access", "/browse"]:
    resp = requests.get(f"https://ieee-dataport.org{path}", headers=headers, timeout=15)
    print(f"Path {path}: status {resp.status_code}")
