"""C0: verifica el paquete publico casmi26-glacier descargado (payload/casmi26-glacier) contra su MANIFEST.json.

    .venv\\Scripts\\python.exe -I experiments\\glacier_tims_c0_20261207\\verify_package.py

Solo lee archivos y calcula sha256; no importa ni ejecuta nada del paquete. Escribe results/package.json.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE / 'payload' / 'casmi26-glacier'
m = json.loads((D / 'MANIFEST.json').read_text(encoding='utf-8'))
files = m['files']
rep = dict(manifest_fields=sorted(next(iter(files.values())).keys()), ok=[], bad=[], missing=[], extra=[])
for name, info in sorted(files.items()):
    p = D / name
    if not p.exists():
        rep['missing'].append(name)
        continue
    b = p.read_bytes()
    h = hashlib.sha256(b).hexdigest()
    exp_h = info.get('sha256')
    exp_n = info.get('bytes', info.get('size'))
    if (exp_h is not None and exp_h != h) or (exp_n is not None and exp_n != len(b)):
        rep['bad'].append(dict(name=name, sha256=h, bytes=len(b), manifest=info))
    else:
        rep['ok'].append(name)
for p in sorted(D.rglob('*')):
    if p.is_file():
        rel = p.relative_to(D).as_posix()
        if rel not in files and rel != 'MANIFEST.json':
            rep['extra'].append(rel)
ck = D / 'ckpt' / 'glacier.pt'
rep['glacier_pt'] = dict(bytes=ck.stat().st_size, sha256=hashlib.sha256(ck.read_bytes()).hexdigest())
rep['runner_sha256'] = hashlib.sha256((D / 'gl_runner.py').read_bytes()).hexdigest()
rep['manifest'] = {k: m.get(k) for k in ('name', 'model', 'ckpt_source_sha256', 'ckpt_params', 'ms_pred_commit', 'rdkit')}
rep['summary'] = dict(ok=len(rep['ok']), bad=len(rep['bad']), missing=len(rep['missing']), extra=len(rep['extra']))
(HERE / 'results' / 'package.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
print(json.dumps({k: rep[k] for k in ('manifest_fields', 'summary', 'bad', 'missing', 'extra', 'glacier_pt', 'manifest')}, indent=1))
