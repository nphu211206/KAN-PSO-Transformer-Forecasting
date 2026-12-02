import requests
from bs4 import BeautifulSoup
import re

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

r = requests.get("https://ieee-dataport.org/datasets", headers=headers, timeout=15)
soup = BeautifulSoup(r.text, "html.parser")

for form in soup.find_all("form"):
    print("Form action:", form.get("action"))
    for inp in form.find_all(["input", "select", "button"]):
        print(f"  {inp.name}: name={inp.get('name')}, type={inp.get('type')}, value={inp.get('value')}")
