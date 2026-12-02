import requests
import zipfile
import io
import os
from bs4 import BeautifulSoup

# 1. Download 50 MVA WEG Data.zip (fetch fresh presigned URL from IEEE DataPort page)
s3_url = "https://ieee-dataport.s3.amazonaws.com/scripts/134991/Data.zip?<PRESIGNED_QUERY_REDACTED>"
dest_dir = "data/discovered/ieee_50mva"
os.makedirs(dest_dir, exist_ok=True)
print("\n--- Downloading 50 MVA WEG Data.zip ---")
try:
    r = requests.get(s3_url, timeout=30)
    print("Status:", r.status_code, "Length:", len(r.content))
    if r.status_code == 200:
        z = zipfile.ZipFile(io.BytesIO(r.content))
        z.extractall(dest_dir)
        print("Extracted files:")
        for name in z.namelist():
            print("  ", name)
    else:
        print("Response:", r.text[:300])
except Exception as e:
    print("Error:", e)

# 2. Inspect Single-phase two-core column transformer temperature test data page
url_temp = "https://ieee-dataport.org/documents/single-phase-two-core-column-transformer-temperature-test-data"
headers = {"User-Agent": "Mozilla/5.0"}
r_temp = requests.get(url_temp, headers=headers)
soup_temp = BeautifulSoup(r_temp.text, "html.parser")
open("data/discovered/single_phase_temp_page.html", "w", encoding="utf-8").write(r_temp.text)

print("\n--- Single-phase transformer temp test data details ---")
# Extract main content text
main_content = soup_temp.find("div", class_="region-content") or soup_temp.find("main")
if main_content:
    print(main_content.get_text(separator="\n", strip=True)[:1500])
