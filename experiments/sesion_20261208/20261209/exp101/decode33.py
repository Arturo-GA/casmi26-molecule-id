import json, re, base64, lzma
from pathlib import Path
R = Path(__file__).resolve().parents[1]
nb = json.loads((R / 'exp98/run607.ipynb').read_text(encoding='utf-8'))
cs = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
s = cs[33]
b = re.search(r"b85decode\('([^']+)'\)", s).group(1)
src = lzma.decompress(base64.b85decode(b)).decode()
(R / 'exp101/cell33_src.py').write_text(src, encoding='utf-8')
print(len(src))
print(src[:1200])
for m in re.finditer(r'^[A-Z_][A-Z0-9_]{2,}\s*=.*$', src, re.M):
    print(m.group(0)[:160])
print('--- tail of wrapper:')
print(s[-600:])
