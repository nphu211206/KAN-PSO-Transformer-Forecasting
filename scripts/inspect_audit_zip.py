import zipfile
import io
import os

zip_path = "data/discovered/zenodo_hits/22904790_transformer-telemetry-integrity-audit-v0.1.0.zip"
with zipfile.ZipFile(zip_path) as z:
    for name in z.namelist():
        if "readme" in name.lower() or "manifest" in name.lower() or "audit" in name.lower():
            print(f"\n=== File: {name} ===")
            content = z.read(name).decode("utf-8", errors="ignore")
            print(content[:1000])
