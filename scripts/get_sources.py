import urllib.request
import urllib.parse
import json
import time

journals = [
    'IEEE Transactions on Power Delivery',
    'IEEE Transactions on Industrial Informatics',
    'IEEE Transactions on Smart Grid',
    'IEEE Transactions on Sustainable Energy',
    'Applied Energy',
    'Electric Power Systems Research',
    'International Journal of Electrical Power & Energy Systems',
    'Energies'
]

source_map = {}
for j in journals:
    url = f'https://api.openalex.org/sources?search={urllib.parse.quote(j)}'
    req = urllib.request.Request(url, headers={'User-Agent': 'ResearchBot/1.0 (mailto:scholar@univ.edu)'})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            d = json.load(resp)
            if d['results']:
                top = d['results'][0]
                source_id = top['id'].split('/')[-1]
                source_map[j] = {
                    'id': source_id,
                    'full_id': top['id'],
                    'name': top['display_name']
                }
                print(f"{j} -> {top['display_name']} ({source_id})")
        time.sleep(0.2)
    except Exception as e:
        print(f"Error fetching {j}: {e}")

with open('data/discovered/journal_source_ids.json', 'w', encoding='utf-8') as f:
    json.dump(source_map, f, indent=2)
print("Saved journal_source_ids.json")
