import os
import openpyxl
from bs4 import BeautifulSoup

# 1. Inspect 50 MVA Note.txt
note_path = "data/discovered/ieee_50mva/Note.txt"
if os.path.exists(note_path):
    with open(note_path, encoding="utf-8", errors="ignore") as f:
        print("=== 50 MVA Note.txt ===")
        print(f.read())

# Inspect Connection_Diagrams_1Ph.xlsx sheets
xlsx_path = "data/discovered/ieee_50mva/Measurements/Connection_Diagrams_1Ph.xlsx"
if os.path.exists(xlsx_path):
    wb = openpyxl.load_workbook(xlsx_path)
    print("\n=== 50 MVA Excel Sheets ===")
    print(wb.sheetnames)
    sheet = wb.active
    for row in list(sheet.iter_rows(values_only=True))[:10]:
        print("  ", row)

# 2. Inspect single_phase_temp_page.html for download links / S3 links
soup = BeautifulSoup(open("data/discovered/single_phase_temp_page.html", encoding="utf-8"), "html.parser")
print("\n=== Single Phase Temp Dataset Page Links ===")
for a in soup.find_all("a", href=True):
    h = a["href"]
    t = a.get_text(strip=True)
    if "download" in h.lower() or "s3" in h.lower() or "file" in h.lower() or any(ext in h.lower() for ext in [".zip", ".csv", ".xlsx", ".mat", ".pdf"]):
        print(f"  {t} -> {h}")
