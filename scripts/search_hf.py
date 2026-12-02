import urllib.request
import json

queries = ['transformer oil', 'substation', 'transformer temperature', 'power transformer', 'ETDataset']
headers = {'User-Agent': 'Mozilla/5.0'}

for q in queries:
    encoded_q = urllib.parse.quote(q)
    url = f'https://huggingface.co/api/datasets?search={encoded_q}&limit=10'
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode())
            print(f'=== HuggingFace search: {q} (Found: {len(data)}) ===')
            for item in data[:5]:
                print(f"  ID: {item.get('id')} | Downloads: {item.get('downloads')} | Likes: {item.get('likes')}")
                print(f"    Tags: {item.get('tags', [])[:5]}")
    except Exception as e:
        print(f'HF Error for {q}: {e}')
