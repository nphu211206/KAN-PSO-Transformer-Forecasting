import urllib.request
import urllib.parse
import json
import time

papers_to_check = [
    {
        'id': 'p3',
        'doi': '10.1109/tpwrd.2026.3748754',
        'title': 'Data-Intensive Capacity Assessment and Overload Risk Mitigation of Distribution Transformers Under High Renewable Integration'
    },
    {
        'id': 'p17',
        'doi': '10.1109/tpwrd.2022.3145003',
        'title': 'Dynamic Thermal Model for Oil Directed Air Forced Power Transformers With Cooling Stage Representation'
    },
    {
        'id': 'p18',
        'doi': '10.1109/tpwrd.2022.3204333',
        'title': 'Test and Analysis on Extended Temperature Rise of 110 kV Transformer Based on Distributed Temperature Sensing'
    },
    {
        'id': 'p20',
        'doi': '10.1109/tpwrd.2021.3123957',
        'title': 'Data Driven Transformer Thermal Model for Condition Monitoring'
    },
    {
        'id': 'p1',
        'doi': '10.1016/j.epsr.2022.108447',
        'title': 'Physics-informed neural networks for modelling power transformer’s dynamic thermal behaviour'
    },
    {
        'id': 'p2',
        'doi': '10.3390/en19174224',
        'title': 'Ambient Temperature-Dependent Parameterization of the IEC 60076-7 Top-Oil Thermal Model'
    },
    {
        'id': 'p25',
        'doi': '10.1109/tpwrd.2020.2999822',
        'title': 'Low-Cost Embedded Optical Sensing Systems For Distribution Transformer Monitoring'
    },
    {
        'id': 'tembo',
        'doi': '10.1016/j.rineng.2026.110645',
        'title': 'Data-driven vs traditional approaches to power transformer’s top-oil temperature estimation'
    },
    {
        'id': 'daminov',
        'doi': '10.1016/j.ijepes.2021.107126',
        'title': 'Assessment of dynamic transformer rating, considering current and temperature limitations'
    }
]

details = {}

for p in papers_to_check:
    doi = p['doi']
    print(f"\nFetching metadata for {p['id']}: {doi}")
    url = f"https://api.openalex.org/works/https://doi.org/{doi}"
    req = urllib.request.Request(url, headers={'User-Agent': 'ResearchBot/1.0 (mailto:scholar@univ.edu)'})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.load(resp)
            authors = [a.get('author', {}).get('display_name') for a in data.get('authorships', [])]
            insts = []
            for a in data.get('authorships', []):
                for ins in a.get('institutions', []):
                    insts.append(ins.get('display_name'))
            details[doi] = {
                'id': p['id'],
                'title': data.get('title'),
                'year': data.get('publication_year'),
                'journal': data.get('primary_location', {}).get('source', {}).get('display_name'),
                'doi': doi,
                'authors': authors,
                'institutions': list(set(insts)),
                'is_oa': data.get('open_access', {}).get('is_oa'),
                'oa_url': data.get('open_access', {}).get('oa_url'),
                'landing_page_url': data.get('primary_location', {}).get('landing_page_url')
            }
            print(f"  Title: {data.get('title')}")
            print(f"  Authors: {authors[:4]}")
            print(f"  Institutions: {list(set(insts))[:3]}")
            print(f"  OA: {data.get('open_access', {}).get('is_oa')} | OA URL: {data.get('open_access', {}).get('oa_url')}")
        time.sleep(0.2)
    except Exception as e:
        print(f"  Error: {e}")

with open('data/discovered/checked_target_paper_details.json', 'w', encoding='utf-8') as f:
    json.dump(details, f, indent=2)
