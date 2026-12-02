import urllib.request
import json

repos = [
    'D-ST-Sword/DPTODataset',
    'Ildar-Daminov/Assessment_Dynamic_Thermal_Rating_of_Transformers',
    'Ildar-Daminov/Demand-response-coupled-with-DTR-of-transformers',
    'alan-456/transformer-fault-dataset'
]

headers = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/vnd.github.v3+json'}

for repo in repos:
    print(f'=== REPO: {repo} ===')
    try:
        url = f'https://api.github.com/repos/{repo}/contents'
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode())
            for item in data:
                name = item['name']
                t = item['type']
                s = item.get('size', 0)
                print(f'  {name} ({t}, {s} bytes)')
    except Exception as e:
        print(f'  Error: {e}')
