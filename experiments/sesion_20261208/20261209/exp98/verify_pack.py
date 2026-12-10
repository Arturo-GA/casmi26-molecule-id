"""Check that packed cells unpack to sources identical (sha) to cosmorin's Iter17 cell and our layer cells."""
import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
it17 = (HERE / 'iter17_cell.py').read_text(encoding='utf-8')
for f in sorted((HERE / 'kernels').rglob('*.ipynb')):
    nb = json.loads(f.read_bytes())
    for i, c in enumerate(nb['cells']):
        s = c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
        if s.startswith('# Cell stored'):
            ns = {}
            exec(s.rsplit('exec(compile', 1)[0], ns)
            src = ns['_pk_src']
            compile(src, 'x', 'exec')
            print(f.name, 'cell', i, len(src), 'is_iter17' if src == it17 else hashlib.sha256(src.encode()).hexdigest()[:12])
