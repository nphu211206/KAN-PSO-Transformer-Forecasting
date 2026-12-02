import urllib.request
import json
import time

queries = [
    'transformer temperature scada',
    '"oil temperature" transformer dataset',
    '"top-oil" transformer',
    'transformer "winding temperature"',
    'transformer fault dataset',
    'transformer thermal rating'
]

headers = {
    'User-Agent': 'Mozilla/5.0',
    'Accept': 'application/vnd.github.v3+json'
}

for q in queries:
    encoded_q = urllib.parse.quote(q)
    url = f'https://api.github.com/search/repositories?q={encoded_q}&sort=stars&order=desc&per_page=10'
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode())
            print(f'=== Query: {q} (Total: {data.get("total_count", 0)}) ===')
            for item in data.get('items', [])[:6]:
                print(f'  {item["full_name"]} (stars: {item["stargazers_count"]})')
                print(f'    Desc: {item.get("description")}')
                print(f'    URL: {item["html_url"]}')
        time.sleep(1) # avoid secondary rate limits
    except Exception as e:
        print(f'Error for {q}: {e}')
