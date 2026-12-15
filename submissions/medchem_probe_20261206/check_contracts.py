"""Comprobaciones antes de subir la sonda MEDCHEM (PROTOCOL.txt, seccion 3).

a) identidad AST de las piezas copiadas de lib.py en kernel/kernel.py;
b) paridad: con masa exacta, 3 mDa y el objetivo excluido, mc_list del kernel reproduce el rr de MC del panel offline
   (58 aciertos de S, 16 de N y 60 fallos al azar, semilla 0);
c) corrida local de punta a punta con el test visible y validacion del CSV.
Uso: .venv\\Scripts\\python.exe -I submissions\\medchem_probe_20261206\\check_contracts.py [a|b|c|all]
"""
import ast
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / 'experiments' / 'medchem_source_20261206'
SB = ROOT / 'experiments' / 'sigbench_20261202' / 'data'
KERNEL = HERE / 'kernel' / 'kernel.py'
NAMES = ['MASS', 'V_MC', 'delta_mass', 'DELTAS', '_RXN', 'rxn', 'apply_transform', 'exact_mass', 'raw_key', 'PS_ADD',
         'PS_TOL', 'PS_TOPK', 'PS_MINM', 'PS_ROWS', 'ps_consensus', 'ps_modcos']
FAIL = []


def check(cond, msg):
    print(('OK   ' if cond else 'FALLO') + ' ' + msg, flush=True)
    if not cond:
        FAIL.append(msg)


def nodes(path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            out.setdefault(n.targets[0].id, []).append(ast.dump(n))
        elif isinstance(n, ast.FunctionDef):
            out.setdefault(n.name, []).append(ast.dump(n))
    return out


def part_a():
    lib, ker = nodes(EXP / 'lib.py'), nodes(KERNEL)
    for name in NAMES:
        check(name in ker and len(ker[name]) == 1 and ker[name] == lib.get(name), f'a) {name} identico a lib.py')
    check(ker.get('VOCABS') == [ast.dump(ast.parse("VOCABS = {'MC': V_MC}").body[0])], "a) VOCABS = {'MC': V_MC}")
    meta = json.loads((HERE / 'kernel' / 'kernel-metadata.json').read_text(encoding='utf-8'))
    check(meta['is_private'] is True and meta['enable_internet'] is False and meta['enable_gpu'] is False,
          'a) metadata privada, sin internet y sin GPU')
    check(meta['competition_sources'] == ['enveda-CASMI26-molecule-id-mass-spectra'], 'a) fuente de la competencia')


def load_kernel():
    spec = importlib.util.spec_from_file_location('probe_kernel', KERNEL)
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    return k


def part_b():
    sys.path.insert(0, str(EXP))
    import lib  # noqa: E402
    import run  # noqa: E402
    k = load_kernel()
    t0 = time.time()
    stats = k.load_cache(str(SB / 'work'), str(SB / 'aux' / 'train_structs.parquet'))
    print('cache local', stats, f'{time.time() - t0:.0f}s', flush=True)
    for key in ('n_spectra', 'n_peaks', 'n_mh_rows', 'n_structs'):
        check(stats[key] == k.EXPECTED[key], f'b) {key} = {stats[key]} igual al esperado del kernel')
    panels = run.build_panels(600, False)
    recs = {}
    for p in ('S', 'N'):
        for line in open(EXP / 'results' / f'per_target_{p}.jsonl', encoding='utf-8'):
            r = json.loads(line)
            recs[(p, r['sid'])] = r
    hits = [(p, t) for p in ('S', 'N') for t in panels[p] if recs[(p, t['sid'])]['MC']['rr'] > 0]
    miss = [(p, t) for p in ('S', 'N') for t in panels[p] if recs[(p, t['sid'])]['MC']['rr'] == 0]
    rng = np.random.default_rng(0)
    pick = hits + [miss[i] for i in sorted(rng.choice(len(miss), size=60, replace=False))]
    check(sum(1 for p, _ in hits if p == 'S') == 58 and sum(1 for p, _ in hits if p == 'N') == 16,
          f'b) aciertos de MC en el panel: S {sum(1 for p, _ in hits if p == "S")}, N {sum(1 for p, _ in hits if p == "N")}')
    bad = []
    t0 = time.time()
    for p, t in pick:
        q = k.ps_consensus(k.spectrum_rows(t['qrows']))
        prods, _ = k.mc_list(q, t['mass'], 0.003, excl_sid=t['sid'], excl_keys=t['keys'], allow_keys=t['keys'])
        keys = list(prods)
        hit = [i for i, kk in enumerate(keys) if kk in t['keys']]
        rr = lib.expected_rr(np.array([prods[kk][0] for kk in keys]), hit[0])[0] if hit else 0.0
        ref = recs[(p, t['sid'])]['MC']['rr']
        if abs(rr - ref) > 1e-12:
            bad.append((p, t['sid'], rr, ref))
    print(f'paridad: {len(pick)} objetivos en {time.time() - t0:.0f}s', flush=True)
    check(not bad, f'b) rr del kernel = rr offline en {len(pick)} objetivos ({len(hits)} aciertos + 60 fallos); '
                   f'diferencias: {bad[:5]}')


def part_c():
    out = Path(os.environ.get('PROBE_OUT_DIR', HERE / 'local_e2e'))
    out.mkdir(exist_ok=True)
    env = dict(os.environ, PROBE_TEST=str(ROOT / 'data' / 'test.parquet'), PROBE_CODE=str(SB / 'code'),
               PROBE_WD=str(SB / 'work'), PROBE_STRUCTS=str(SB / 'aux' / 'train_structs.parquet'), PROBE_OUT=str(out),
               PYTHONHASHSEED='0')
    t0 = time.time()
    r = subprocess.run([sys.executable, '-I', str(KERNEL)], env=env, capture_output=True, text=True)
    (out / 'kernel_stdout.txt').write_text(r.stdout + '\n--- stderr ---\n' + r.stderr, encoding='utf-8')
    print(r.stdout[-3000:], flush=True)
    check(r.returncode == 0, f'c) kernel local termina con codigo 0 ({time.time() - t0:.0f}s); stderr: {r.stderr[-500:]}')
    if r.returncode != 0:
        return
    import pandas as pd
    k = load_kernel()
    sub = pd.read_csv(out / 'submission.csv')
    test_ids = list(dict.fromkeys(pd.read_parquet(ROOT / 'data' / 'test.parquet', columns=['molecule_id']).molecule_id))
    try:
        v = k.validate(sub, test_ids)
        check(True, f'c) submission.csv valido: {v}')
    except AssertionError as e:
        check(False, f'c) submission.csv invalido: {e}')
    rep = json.loads((out / 'probe_report.json').read_text(encoding='utf-8'))['report']
    check(all(rep['checks'].values()), f"c) sha256 y cache locales iguales a lo esperado: {rep['checks']}")


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if part in ('a', 'all'):
        part_a()
    if part in ('b', 'all'):
        part_b()
    if part in ('c', 'all'):
        part_c()
    print(f'\n{len(FAIL)} fallos' + ('' if not FAIL else ': ' + ' | '.join(FAIL)))
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
