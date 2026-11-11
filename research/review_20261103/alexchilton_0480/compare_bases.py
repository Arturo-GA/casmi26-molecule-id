"""Compara estructuralmente el notebook publico 0.479 (que ya fijamos) con el 0.480 Neural Ensemble.

Qué mira, sin ejecutar nada: celdas de codigo y su firma, el blob FROZEN en base64 y su sha256
(para saber si la base congelada de abajo es la misma), los modulos que define cada uno con su
sha256, y el diff de los modulos comunes. Solo lectura.
usage: python -I compare_bases.py
"""
import json, re, hashlib, base64, difflib
from pathlib import Path

A = Path(r'C:\Kaggle\CASMI 2026\research\review_20261101\alexchilton\casmi26-lb-0-479-midx-exact-dedup-fill.ipynb')
B = Path(r'C:\Users\Arturo\AppData\Local\Temp\claude\eb800354dc7f5661\bb6026ce-3bad-4533-b013-dad300af9a83\scratchpad\pub\a480\casmi26-lb-0-480-neural-ensemble.ipynb')


def cells(path):
    nb = json.loads(path.read_text(encoding='utf-8'))
    out = []
    for i, c in enumerate(nb['cells']):
        src = ''.join(c['source'])
        out.append(dict(index=i, kind=c['cell_type'], chars=len(src), src=src))
    return out


def signature(src):
    for line in src.splitlines():
        s = line.strip()
        if s and not s.startswith('#'):
            return s[:110]
    for line in src.splitlines():
        if line.strip():
            return line.strip()[:110]
    return '(vacia)'


def frozen_blobs(code):
    """Los notebooks guardan la base congelada como una cadena base64 larga."""
    out = {}
    for name, pattern in (('b64_assign', r"([A-Z_0-9]+)\s*=\s*['\"]([A-Za-z0-9+/=]{5000,})['\"]"),):
        for m in re.finditer(pattern, code, re.S):
            var, blob = m.group(1), m.group(2)
            out[var] = dict(chars=len(blob), sha256=hashlib.sha256(blob.encode()).hexdigest())
    return out


def modules_of(code):
    """MODULES = {'runner.py': '''...''', ...}: se extrae por ejecucion controlada del literal."""
    m = re.search(r"MODULES\s*=\s*\{", code)
    if not m:
        return {}
    start = m.end() - 1
    depth = 0
    for j in range(start, len(code)):
        if code[j] == '{':
            depth += 1
        elif code[j] == '}':
            depth -= 1
            if depth == 0:
                literal = code[start:j + 1]
                break
    else:
        return {}
    try:
        data = eval(literal, {'__builtins__': {}}, {})
    except Exception as exc:
        return {'__error__': repr(exc)}
    return {k: v for k, v in data.items() if isinstance(v, str)}


report = {}
for tag, path in (('v0479', A), ('v0480', B)):
    cs = cells(path)
    code = '\n'.join(c['src'] for c in cs if c['kind'] == 'code')
    mods = modules_of(code)
    report[tag] = dict(
        file=path.name, cells=len(cs), code_cells=sum(1 for c in cs if c['kind'] == 'code'),
        notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        frozen=frozen_blobs(code),
        modules={k: dict(chars=len(v), sha256=hashlib.sha256(v.encode()).hexdigest())
                 for k, v in mods.items() if not k.startswith('__')},
        module_error=mods.get('__error__'),
        cell_signatures=[dict(i=c['index'], kind=c['kind'], chars=c['chars'], first=signature(c['src']))
                         for c in cs if c['kind'] == 'code'],
        _mods=mods, _cells=cs)

print('=' * 100)
for tag in ('v0479', 'v0480'):
    r = report[tag]
    print(f"{tag}: {r['file']}  celdas {r['cells']} (codigo {r['code_cells']})  sha {r['notebook_sha256'][:16]}")
    print('   FROZEN:', json.dumps({k: (v['chars'], v['sha256'][:16]) for k, v in r['frozen'].items()}))
    print('   modulos:', json.dumps({k: (v['chars'], v['sha256'][:12]) for k, v in r['modules'].items()}, indent=None))
    if r['module_error']:
        print('   error al leer MODULES:', r['module_error'])
print('=' * 100)
fa = report['v0479']['frozen']; fb = report['v0480']['frozen']
same_frozen = {k: (fa[k]['sha256'] == fb[k]['sha256']) for k in set(fa) & set(fb)}
print('MISMA BASE CONGELADA?', json.dumps(same_frozen))
ma, mb = report['v0479']['_mods'], report['v0480']['_mods']
print('modulos solo en 0.479:', sorted(set(ma) - set(mb) - {'__error__'}))
print('modulos solo en 0.480:', sorted(set(mb) - set(ma) - {'__error__'}))
for k in sorted(set(ma) & set(mb)):
    if k.startswith('__'):
        continue
    if ma[k] == mb[k]:
        print(f'  {k}: IDENTICO')
    else:
        d = list(difflib.unified_diff(ma[k].splitlines(), mb[k].splitlines(), lineterm='', n=1))
        print(f'  {k}: DIFERENTE, {len(d)} lineas de diff')
print('=' * 100)
print('FIRMAS DE CELDAS 0.480')
for c in report['v0480']['cell_signatures']:
    print(f"  [{c['i']:2d}] {c['chars']:7d}  {c['first']}")
out = Path(__file__).with_name('compare_bases.json')
out.write_text(json.dumps({t: {k: v for k, v in report[t].items() if not k.startswith('_')} for t in report},
                          indent=1), encoding='utf8')
print('escrito', out)
