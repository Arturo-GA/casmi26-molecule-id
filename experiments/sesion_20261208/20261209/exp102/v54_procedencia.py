"""EXP102 / V54: provenance receipt for the three checkpoints the kernel loads.

Nothing here is executed or unpickled. A .pt is a zip; this reads its member names and scans the
pickle bytes for printable strings only, then looks for the words that decide the question: 'nist'
versus 'msg' / 'massspecgym', plus any dataset path or config name left inside.

torch.load is NEVER called. Unpickling these files would run their code.
"""
import hashlib
import re
import sys
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

HERE = Path(__file__).resolve().parent
FILES = [
    ('gen.pt', HERE / 'neg_out/pkg_casmi26-iceberg/ckpt/gen.pt', 'deef0451'),
    ('inten.pt', HERE / 'neg_out/pkg_casmi26-iceberg/ckpt/inten.pt', 'c49e330e'),
    ('glacier.pt', HERE / 'neg_out/pkg_casmi26-glacier/ckpt/glacier.pt', '9192e4c2'),
]
WORDS = ('nist', 'msg', 'massspecgym', 'mass_spec_gym', 'canopus', 'gnps',
         'strategy', 'dataset', 'split', 'labels')


def strings(b, lo=5):
    return re.findall(rb'[ -~]{%d,}' % lo, b)


for name, p, expect in FILES:
    if not p.exists():
        print(f'{name}: NO esta en {p}')
        continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    ok = h.startswith(expect)
    print(f'\n=== {name} ===')
    print(f'  ruta    {p}')
    print(f'  bytes   {p.stat().st_size}')
    print(f'  sha256  {h}')
    print(f'  esperado {expect}...  -> {"COINCIDE" if ok else "NO COINCIDE"}')
    try:
        z = zipfile.ZipFile(p)
    except zipfile.BadZipFile:
        print('  no es un zip: no se puede inspeccionar sin deserializar')
        continue
    names = z.namelist()
    print(f'  miembros del zip: {len(names)} | ejemplos {names[:4]}')
    hits = {}
    for n in names:
        if n.endswith(('.pkl', '.json', '.yaml', '.yml', '.txt')) or n.endswith('data.pkl'):
            try:
                b = z.read(n)
            except Exception:
                continue
            for s in strings(b):
                t = s.decode('ascii', 'ignore')
                low = t.lower()
                for w in WORDS:
                    if w in low:
                        hits.setdefault(w, set()).add(t[:110])
    if not hits:
        print('  sin cadenas legibles de interes en los miembros de texto')
    for w in WORDS:
        if w in hits:
            vals = sorted(hits[w])[:6]
            print(f'  [{w}] {len(hits[w])} cadenas, p.ej.:')
            for v in vals:
                print(f'       {v}')
    print(f'  VEREDICTO de cadenas: '
          f'{"aparece nist" if "nist" in hits else "NO aparece nist"}')
