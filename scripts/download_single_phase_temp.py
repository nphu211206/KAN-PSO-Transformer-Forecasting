import requests
from bs4 import BeautifulSoup
import os

url = "https://ieee-dataport.org/documents/single-phase-two-core-column-transformer-temperature-test-data"
headers = {"User-Agent": "Mozilla/5.0"}
r = requests.get(url, headers=headers)
soup = BeautifulSoup(r.text, "html.parser")

docx_link = None
for a in soup.find_all("a", href=True):
    if "temperature data.docx" in a.get_text() or "temperature%20data.docx" in a["href"]:
        docx_link = a["href"]
        break

print("Fresh docx link:", docx_link)
if docx_link:
    dest_path = "data/discovered/single_phase_temperature_data.docx"
    r_dl = requests.get(docx_link, timeout=30)
    print("Download status:", r_dl.status_code, "Length:", len(r_dl.content))
    if r_dl.status_code == 200:
        with open(dest_path, "wb") as f:
            f.write(r_dl.content)
        print("Saved to", dest_path)
        
        # Read text from docx
        try:
            import docx
            doc = docx.Document(dest_path)
            print("Paragraphs:", len(doc.paragraphs))
            for p in doc.paragraphs[:10]:
                if p.text.strip():
                    print("  P:", p.text.strip())
            print("Tables:", len(doc.tables))
            for t_idx, table in enumerate(doc.tables):
                print(f"Table {t_idx}: {len(table.rows)} rows x {len(table.columns)} cols")
                for row in table.rows[:5]:
                    print("   ", [c.text.strip() for c in row.cells])
        except Exception as e:
            print("Docx parse error:", e)
    else:
        print("Response:", r_dl.text[:300])
