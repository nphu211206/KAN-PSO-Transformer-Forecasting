import requests
import fitz  # PyMuPDF
import io
import os

pdf_records = [
    {
        "id": 10409577,
        "name": "segan_grey_box.pdf",
        "url": "https://zenodo.org/api/records/10409577/files/1-s2.0-S2352467723000565-main.pdf/content"
    },
    {
        "id": 18744721,
        "name": "isgt_top_oil_anomaly.pdf",
        "url": "https://zenodo.org/api/records/18744721/files/Data%20Driven%20Model%20Agnostic%20Methodology%20for%20Transformers%20Top%20Oil%20Anomaly%20Detection.pdf/content"
    }
]

dest_dir = "data/discovered/zenodo_papers"
os.makedirs(dest_dir, exist_ok=True)

for p in pdf_records:
    print(f"\n--- Downloading Zenodo {p['id']}: {p['name']} ---")
    fpath = os.path.join(dest_dir, p["name"])
    if not os.path.exists(fpath):
        r = requests.get(p["url"], timeout=30)
        if r.status_code == 200:
            with open(fpath, "wb") as f:
                f.write(r.content)
            print(f"Downloaded {len(r.content)} bytes to {fpath}")
        else:
            print(f"Failed status: {r.status_code}")
            continue
    
    doc = fitz.open(fpath)
    print(f"Total pages: {len(doc)}")
    full_text = ""
    for idx, page in enumerate(doc):
        text = page.get_text() or ""
        full_text += f"\n--- Page {idx+1} ---\n" + text
    
    print(f"\nKeyword analysis for {p['name']}:")
    for kw in ["data availability", "case study", "measurement", "sensor", "pt100", "sampling", "scada", "github"]:
        matches = [line.strip() for line in full_text.split("\n") if kw.lower() in line.lower()]
        print(f"  Keyword '{kw}': {len(matches)} matches")
        for m in matches[:3]:
            print(f"    > {m[:120]}")
    
    txt_out = os.path.join(dest_dir, p["name"] + ".txt")
    with open(txt_out, "w", encoding="utf-8") as f:
        f.write(full_text)
    print(f"Saved text to {txt_out}")
