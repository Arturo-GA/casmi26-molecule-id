"""Minimal local patch of the FraGNNet checkout (commit 1ebbe0fa) for the CASMI pilot. Idempotent; prints what it changed.
1. Package __init__.py files that import sibling modules missing from the public repository (e.g. model/siamese_gnn_model,
   model/spectrum_encoder, pl_model/mces_pl) -> those imports become optional.
2. utils/setup_utils.py imports the ICEBERG / GrAFF / MassFormer baselines (torch_scatter, DGL) at module load -> optional.
No FraGNNet model, loss or data code is modified.  usage: patch_fragnnet.py <repo_dir>"""
import re, sys
from pathlib import Path

R = Path(sys.argv[1]) / 'src' / 'fragnnet'
WRAP = 'try:\n    {line}\nexcept Exception as _e:  # casmi pilot patch: optional / missing upstream module\n    pass\n'


def wrap_lines(p, pred):
    s = p.read_text(); lines = s.split('\n'); out = []; i = 0; changed = False
    while i < len(lines):
        line = lines[i]
        if (line.startswith('from ') or line.startswith('import ')) and pred(line) and not (out and out[-1].strip() == 'try:'):
            block = [line]
            if line.rstrip().endswith('('):                      # multi-line import
                while not lines[i].rstrip().endswith(')'): i += 1; block.append(lines[i])
            out.append('try:'); out += ['    ' + b for b in block]; out += ['except Exception as _e:  # casmi pilot patch', '    pass']; changed = True
        else: out.append(line)
        i += 1
    if changed: p.write_text('\n'.join(out)); print('patched', p.relative_to(R))


for init in R.rglob('__init__.py'):
    def missing(line, d=init.parent):
        m = re.match(r'from \.(\w+) import', line)
        return bool(m) and not (d / f'{m.group(1)}.py').exists() and not (d / m.group(1)).is_dir()
    wrap_lines(init, missing)
wrap_lines(R / 'utils' / 'setup_utils.py', lambda l: any(k in l for k in ('fragnnet.iceberg', 'fragnnet.graff', 'fragnnet.massformer')))


def getattr_imports(p, module, names):
    """'from <module> import (A, B, ...)' -> attribute lookups that tolerate names missing upstream."""
    s = p.read_text(); m = re.search(r'from ' + re.escape(module) + r' import \(([^)]*)\)\n', s) or re.search(r'from ' + re.escape(module) + r' import ([^\n(]+)\n', s)
    if not m or '_casmi_mod' in s: return
    got = [x.strip() for x in m.group(1).replace('\n', ',').split(',') if x.strip()]
    repl = f'import {module} as _casmi_mod_{abs(hash(module)) % 10000}  # casmi pilot patch: tolerate names missing upstream\n'
    alias = f'_casmi_mod_{abs(hash(module)) % 10000}'
    repl = f'import importlib as _il\n{alias} = _il.import_module("{module}")  # casmi pilot patch: tolerate names missing upstream\n'
    repl += ''.join(f'{n} = getattr({alias}, "{n}", None)\n' for n in got)
    p.write_text(s.replace(m.group(0), repl, 1)); print('patched names', p.relative_to(R), module, got)


getattr_imports(R / 'utils' / 'setup_utils.py', 'fragnnet.pl_model', None)
getattr_imports(R / 'utils' / 'setup_utils.py', 'fragnnet.dataset', None)
