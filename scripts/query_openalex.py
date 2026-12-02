import urllib.request
import json
import urllib.parse
import time
import os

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

results = []
os.makedirs('data/discovered', exist_ok=True)

for j in journals:
    params = {
        'search': 'transformer top oil temperature OR hot spot temperature',
        'filter': f'from_publication_date:2020-01-01,primary_location.source.display_name.search:{j}',
        'per-page': 25
    }
    url = f'https://api.openalex.org/works?{urllib.parse.urlencode(params)}'
    req = urllib.request.Request(url, headers={'User-Agent': 'AcademicReviewer/1.0 (mailto:scholar@univ.edu)'})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.load(resp)
            count = data.get('meta', {}).get('count', 0)
            items = data.get('results', [])
            print(f'{j}: {count} total works found')
            for it in items:
                title = it.get('title')
                doi = it.get('doi')
                year = it.get('publication_year')
                oa = it.get('open_access', {}).get('is_oa')
                oa_url = it.get('open_access', {}).get('oa_url')
                # get abstract if present
                abstract_inverted = it.get('abstract_inverted_index')
                abstract = ''
                if abstract_inverted:
                    word_positions = []
                    for word, positions in abstract_inverted.items():
                        for pos in positions:
                            word_positions.append((pos, word))
                    word_positions.sort()
                    abstract = ' '.join([w for _, w in word_positions])
                
                results.append({
                    'journal': j,
                    'title': title,
                    'doi': doi,
                    'year': year,
                    'is_oa': oa,
                    'oa_url': oa_url,
                    'id': it.get('id'),
                    'abstract': abstract[:1000]
                })
        time.sleep(0.3)
    except Exception as e:
        print(f'Error querying {j}: {e}')

print(f'Total candidates collected: {len(results)}')
with open('data/discovered/openalex_journal_papers.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2)
