"""Genera kernel/kernel.py y kernel/kernel-metadata.json de la sonda MEDCHEM (ver PROTOCOL.txt).

kernel.py = kernel_src.py con el marcador '# @@LIB@@' reemplazado por las piezas de
experiments/medchem_source_20261206/lib.py copiadas tal cual (texto fuente exacto via ast):
MASS, V_MC, delta_mass, DELTAS, _RXN, rxn, apply_transform, exact_mass, raw_key, constantes PS, ps_consensus y ps_modcos.
No editar kernel/kernel.py: editar kernel_src.py o lib.py y volver a correr build.py.
Uso: .venv\\Scripts\\python.exe -I submissions\\medchem_probe_20261206\\build.py
"""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIB = ROOT / 'experiments' / 'medchem_source_20261206' / 'lib.py'
SRC = HERE / 'kernel_src.py'
OUT = HERE / 'kernel'

# orden de emision; VOCABS propio del kernel va justo despues de V_MC
ASSIGN_NAMES = ['MASS', 'V_MC', 'DELTAS', '_RXN', 'PS_ADD', 'PS_TOL', 'PS_TOPK', 'PS_MINM', 'PS_ROWS']
FUNC_NAMES = ['delta_mass', 'rxn', 'apply_transform', 'exact_mass', 'raw_key', 'ps_consensus', 'ps_modcos']
ORDER = ['MASS', 'V_MC', '@VOCABS', 'delta_mass', 'DELTAS', '_RXN', 'rxn', 'apply_transform', 'exact_mass', 'raw_key',
         'PS_ADD', 'PS_TOL', 'PS_TOPK', 'PS_MINM', 'PS_ROWS', 'ps_consensus', 'ps_modcos']


def lib_segments():
    src = LIB.read_text(encoding='utf-8')
    tree = ast.parse(src)
    seg = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ASSIGN_NAMES:
                seg[name] = ast.get_source_segment(src, node)
        elif isinstance(node, ast.FunctionDef) and node.name in FUNC_NAMES:
            seg[node.name] = ast.get_source_segment(src, node)
    missing = [n for n in ASSIGN_NAMES + FUNC_NAMES if n not in seg]
    assert not missing, missing
    return seg, hashlib.sha256(src.encode('utf-8')).hexdigest()


def main():
    seg, lib_sha = lib_segments()
    parts = []
    for n in ORDER:
        if n == '@VOCABS':
            parts.append("VOCABS = {'MC': V_MC}  # el kernel solo usa la fuente MC")
        else:
            parts.append(seg[n])
    block = (f'# ---- copiado tal cual de experiments/medchem_source_20261206/lib.py (sha256 {lib_sha}) por build.py ----\n'
             + '\n\n\n'.join(parts) + '\n# ---- fin de la copia ----')
    src = SRC.read_text(encoding='utf-8')
    assert src.count('# @@LIB@@') == 1
    kernel = src.replace('# @@LIB@@', block)
    compile(kernel, 'kernel.py', 'exec')
    OUT.mkdir(exist_ok=True)
    (OUT / 'kernel.py').write_text(kernel, encoding='utf-8', newline='\n')
    meta = {
        'id': 'jarturo/casmi26-medchem-probe',
        'title': 'casmi26-medchem-probe',
        'code_file': 'kernel.py',
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': False,
        'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': ['ahmedberatozer/casmi26-v3-models', 'ahmedberatozer/casmi26-v2-pool',
                            'metric/rdkit-2026-3-3-wheel'],
        'competition_sources': ['enveda-CASMI26-molecule-id-mass-spectra'],
        'kernel_sources': [],
        'model_sources': [],
    }
    (OUT / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8', newline='\n')
    ksha = hashlib.sha256((OUT / 'kernel.py').read_bytes()).hexdigest()
    print('kernel.py', len(kernel.splitlines()), 'lineas, sha256', ksha, '| lib.py sha256', lib_sha)


if __name__ == '__main__':
    main()
