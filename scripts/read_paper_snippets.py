import re

def search_text(path, title):
    print(f"\n==================== {title} ====================")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    
    # Print Data availability section
    match = re.search(r"Data availability.*?(?=\n\n[A-Z]|\n[0-9]|\Z)", text, re.IGNORECASE | re.DOTALL)
    if match:
        print("DATA AVAILABILITY STATEMENT:")
        print(match.group(0)[:500])
    
    # Print transformer specs / case study
    for pat in [r"(?:transformer|test bench|field test|pilot|dataset|experimental).*?(?:\d+\s*MVA|\d+\s*kVA|cooling|ONAN|ONAF)", r"Table \d+.*?(?:\n.*?){1,10}"]:
        m2 = re.findall(pat, text, re.IGNORECASE)
        if m2:
            print("\nTRANSFORMER / TEST SETUP MATCHES:")
            for m in m2[:3]:
                print("  -->", m.strip().replace("\n", " ")[:200])

search_text("data/discovered/zenodo_papers/segan_grey_box.pdf.txt", "SEGAN Grey-box 2023")
search_text("data/discovered/zenodo_papers/isgt_top_oil_anomaly.pdf.txt", "ISGT Top Oil Anomaly 2025")
