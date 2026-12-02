import urllib.request
import urllib.parse
import json
import time
import re
import os

with open('data/discovered/journal_source_ids.json', 'r', encoding='utf-8') as f:
    source_map = json.load(f)

search_phrases = [
    'transformer top oil temperature',
    'transformer winding hot spot',
    'transformer dynamic thermal rating',
    'transformer thermal model validation',
    'transformer fiber optic temperature',
    'transformer scada temperature dataset'
]

all_papers = {}

for j_name, s_info in source_map.items():
    s_id = s_info['id']
    print(f"\n====================\nMining: {j_name} ({s_id})")
    for phrase in search_phrases:
        params = {
            'search': phrase,
            'filter': f'from_publication_date:2020-01-01,primary_location.source.id:{s_id}',
            'per-page': 25
        }
        url = f'https://api.openalex.org/works?{urllib.parse.urlencode(params)}'
        req = urllib.request.Request(url, headers={'User-Agent': 'AcademicSurveyBot/1.0 (mailto:scholar@univ.edu)'})
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.load(resp)
                items = data.get('results', [])
                total = data.get('meta', {}).get('count', 0)
                print(f"  Phrase '{phrase}': {total} matches (fetched {len(items)})")
                for it in items:
                    doi = it.get('doi')
                    if not doi:
                        continue
                    if doi in all_papers:
                        continue
                    
                    title = it.get('title')
                    year = it.get('publication_year')
                    oa = it.get('open_access', {}).get('is_oa')
                    oa_url = it.get('open_access', {}).get('oa_url')
                    authors = [a.get('author', {}).get('display_name') for a in it.get('authorships', [])]
                    
                    abstract_inverted = it.get('abstract_inverted_index')
                    abstract = ''
                    if abstract_inverted:
                        word_positions = []
                        for word, positions in abstract_inverted.items():
                            for pos in positions:
                                word_positions.append((pos, word))
                        word_positions.sort()
                        abstract = ' '.join([w for _, w in word_positions])
                    
                    all_papers[doi] = {
                        'doi': doi,
                        'title': title,
                        'journal': j_name,
                        'year': year,
                        'authors': authors[:6],
                        'is_oa': oa,
                        'oa_url': oa_url,
                        'abstract': abstract,
                        'landing_page_url': it.get('primary_location', {}).get('landing_page_url'),
                        'matched_phrase': phrase
                    }
            time.sleep(0.15)
        except Exception as e:
            print(f"  Error querying '{phrase}': {e}")
            time.sleep(0.5)

print(f"\nTotal unique papers collected: {len(all_papers)}")

# Save raw collected papers
with open('data/discovered/mined_target_papers.json', 'w', encoding='utf-8') as f:
    json.dump(list(all_papers.values()), f, indent=2)
print("Saved to data/discovered/mined_target_papers.json")
