"""EXP102 / C72: the three classes of truth, and the VT and STRAT ablations inside each.

Class 1: the truth's InChIKey14 is in train.parquet - memorised, the library layer can find it.
Class 2: not in train, but the truth IS somewhere in the pipeline's own candidate pool for that
         molecule, so it is reachable by re-ranking alone.
Class 3: in neither - unreachable without changing retrieval.

Pool sources, all per-molecule, so "reachable" means reachable FOR THAT molecule and not merely
present somewhere in a catalogue: frozen_candidate_evidence.parquet, eng_lists.json, pc_lists.json,
vt_lists.json, plus the submitted top-25 itself.

Also writes investigacion/mapa_inchikey14_smiles.json, the key -> SMILES map assembled from the panel
label files, which A64 needed and could only cover 51 % from the sources it knew about.
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / 'exp101'))
import p7  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
TRAIN = R / 'exp92/np_input/comp/train.parquet'
SPEC = R / 'exp100/out/w_base/effective_query_spectra.parquet'
F = {
    'arm1': R / 'exp100/out/w_base/submission_arm1.csv',
    'B': R / 'exp100/out/w_nostrat/submission_arm1.csv',
    'novt': R / 'exp100/out/w_novt/submission_arm1.csv',
}
ETIQ = [
    'experiments/sesion_20261208/exp03/panel/ciead/labels.json',
    'experiments/sesion_20261208/exp07/myco_panel/labels.json',
    'experiments/sesion_20261208/exp03/panel/labels.json',
    'experiments/sesion_20261208/exp29/labels.json',
    'exp03/panel/ciead/labels.json', 'exp07/myco_panel/labels.json',
    'exp03/panel/labels.json', 'exp29/labels.json',
]
BOOT = 4000


def lists_of(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [p7.mk(x) for x in s.split(';')][:25] for m, s in d.iloc[:, :2].values}


def mapa_smiles():
    """key -> SMILES from every label file that carries both; reports each file's contribution."""
    m, visto = {}, []
    cands = [R / x for x in ETIQ] + list(R.rglob('labels.json'))
    for p in cands:
        if not p.is_file() or str(p) in visto:
            continue
        visto.append(str(p))
        try:
            d = json.loads(p.read_text(encoding='utf-8'))
        except Exception:
            continue
        filas = d if isinstance(d, list) else d.get('labels', [])
        n = 0
        for r in filas:
            if not isinstance(r, dict):
                continue
            s = r.get('smiles') or r.get('normalized_smiles')
            if not s:
                continue
            k = r.get('key') or r.get('metric_key') or r.get('inchikey14') or p7.mk(s)
            if k and k not in m:
                m[k] = s
                n += 1
        if n:
            print(f'  {p.relative_to(R)}: +{n} claves')
    return m


def pool_por_molecula():
    """molecule_id -> set of candidate metric_keys, from every per-molecule source on disk."""
    pool = {}
    ev = R / 'exp100/out/w_base/frozen_candidate_evidence.parquet'
    d = pd.read_parquet(ev, columns=['molecule_id', 'metric_key'])
    for mm, k in d.values:
        pool.setdefault(mm, set()).add(k)
    print(f'  frozen_candidate_evidence: {len(d)} filas, {len(pool)} moleculas')
    for nombre in ('eng_lists.json', 'pc_lists.json', 'vt_lists.json'):
        p = R / 'exp100/out/w_base' / nombre
        if not p.is_file():
            continue
        try:
            d = json.loads(p.read_text(encoding='utf-8'))
        except Exception:
            continue
        n = 0
        for mm, v in (d.items() if isinstance(d, dict) else []):
            for s in _smiles_de(v):
                pool.setdefault(mm, set()).add(p7.mk(s))
                n += 1
        print(f'  {nombre}: +{n} candidatas')
    return pool


def _smiles_de(v):
    """Pull SMILES out of whatever shape a list file uses, without assuming one."""
    if isinstance(v, str):
        yield v
    elif isinstance(v, list):
        for x in v:
            yield from _smiles_de(x)
    elif isinstance(v, dict):
        for k in ('smiles', 'smi', 'cand', 'candidate'):
            if isinstance(v.get(k), str):
                yield v[k]
        for k in ('cands', 'candidates', 'lists', 'items'):
            if k in v:
                yield from _smiles_de(v[k])


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    L = {k: lists_of(p) for k, p in F.items()}
    sp = pd.read_parquet(SPEC, columns=['molecule_id', 'instrument_type'])
    tims = {m for m, g in sp.groupby('molecule_id')
            if any('tims' in str(x).lower() for x in g.instrument_type)}

    print('--- mapa clave -> SMILES ---')
    m2s = mapa_smiles()
    out = R / 'investigacion/mapa_inchikey14_smiles.json'
    out.write_text(json.dumps(m2s, ensure_ascii=False, indent=0), encoding='utf-8')
    print(f'  total {len(m2s)} claves -> {out.relative_to(R)}')

    print('\n--- pool por molecula ---')
    pool = pool_por_molecula()
    for k, d in L.items():
        for mm, ls in d.items():
            pool.setdefault(mm, set()).update(ls)

    tk = set(pd.read_parquet(TRAIN, columns=['inchikey14'])['inchikey14'].dropna().unique())
    print(f'  claves en train: {len(tk)}')

    def clase(m):
        t = lab[m][0]
        if t in tk:
            return 1
        return 2 if t in pool.get(m, ()) else 3

    for nombre, ms in (('357 limpias', [m for m, v in lab.items() if v[1] != 'np250']),
                       ('74 timsTOF', [m for m, v in lab.items()
                                       if v[1] != 'np250' and m in tims])):
        c = {1: 0, 2: 0, 3: 0}
        for m in ms:
            c[clase(m)] += 1
        n = len(ms)
        print(f'\n{nombre} (n={n}): clase 1 {c[1]} ({c[1] / n:.1%}) | '
              f'clase 2 {c[2]} ({c[2] / n:.1%}) | clase 3 {c[3]} ({c[3] / n:.1%})'
              f'   [referencia 16/45/39]')

    rnd = random.Random(20261212)

    def rr(keys, t):
        return 1. / (keys.index(t) + 1) if t in keys else 0.

    for base, top in (('arm1', 'novt'), ('arm1', 'B')):
        print(f'\n--- {top} frente a {base}, por clase (limpias) ---')
        for cl in (1, 2, 3):
            ms = [m for m, v in lab.items() if v[1] != 'np250' and clase(m) == cl]
            if not ms:
                print(f'  clase {cl}: n=0')
                continue
            d = [rr(L[top][m], lab[m][0]) - rr(L[base][m], lab[m][0]) for m in ms]
            div = [m for m in ms if L[base][m][:1] != L[top][m][:1]]
            w = sum(1 for m in div if L[top][m][:1] == [lab[m][0]])
            l = sum(1 for m in div if L[base][m][:1] == [lab[m][0]])
            bs = sorted(sum(d[rnd.randrange(len(d))] for _ in d) / len(d) for _ in range(BOOT))
            print(f'  clase {cl} n={len(ms):4d} | {base} '
                  f'{sum(rr(L[base][m], lab[m][0]) for m in ms) / len(ms):.5f} -> {top} '
                  f'{sum(rr(L[top][m], lab[m][0]) for m in ms) / len(ms):.5f} | '
                  f'delta {sum(d) / len(d):+.5f} [{bs[int(.025 * BOOT)]:+.5f}, '
                  f'{bs[int(.975 * BOOT)]:+.5f}] | cabezas {len(div)} ({w} a favor, {l} en contra)')


if __name__ == '__main__':
    main()
