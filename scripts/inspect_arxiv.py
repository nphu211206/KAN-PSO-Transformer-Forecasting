import urllib.request
import re

url = 'https://arxiv.org/abs/2501.16831'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
try:
    with urllib.request.urlopen(req, timeout=10) as resp:
        html = resp.read().decode('utf-8', errors='ignore')
        for m in re.finditer(r'<blockquote class="abstract mathjax"><span class="descriptor">Abstract:</span>(.*?)</blockquote>', html, re.S):
            print("Abstract:", m.group(1).strip())
        for m in re.finditer(r'<td class="tablecell comments mathjax">(.*?)</td>', html, re.S):
            print("Comments:", m.group(1).strip())
except Exception as e:
    print('Error:', e)
