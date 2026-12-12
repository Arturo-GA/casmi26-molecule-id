"""EXP102: independent evaluation of Codex's variant C against A, B (w_nostrat) and B'.

C's ranking comes from investigacion/codex/laboratorio/panel607_cartera_notebook.csv, measured here
with our own key (p7.mk) and our own labels, not with Codex's numbers.

Two things are checked, and the second is the one that could void the result:
  1. MRR, head wins and losses on the clean 357, per panel, and on np250 apart.
  2. Leakage: do the molecules C was calibrated on (GNPS384, 238 isomer groups per CARTERA_CALIBRADA.md)
     share InChIKey14 with the clean 357? If they do, the +0.0058 is not an out-of-sample number.
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

LAB = ROOT / 'investigacion/codex/laboratorio'
SRC = {
    'A (0,532)': ROOT / 'exp100/out/w_base/submission.csv',
    'B (sin STRAT)': ROOT / 'exp100/out/w_nostrat/submission.csv',
    'C (calibrada)': LAB / 'panel607_cartera_notebook.csv',
    'C sin MT8': LAB / 'panel607_cartera_sin_MT8.csv',
}
BOOT = 4000


def lists_of(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [p7.mk(x) for x in s.split(';')][:25] for m, s in d.iloc[:, :2].values}


def main():
    lab = json.loads((ROOT / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    L = {}
    for k, p in SRC.items():
        if p.exists():
            L[k] = lists_of(p)
            print(f'{k:16s} {len(L[k])} listas  ({p.name})')
        else:
            print(f'{k:16s} NO esta: {p}')

    def rr(keys, tk):
        return 1. / (keys.index(tk) + 1) if tk in keys else 0.

    groups = [('limpias 357', lambda v: v[1] != 'np250', None),
              ('np250', lambda v: v[1] == 'np250', None)]
    for pn in ('ciead', 'rypar', 'myco', 'mfsa', 'mycoext'):
        groups.append((f'  panel {pn}', lambda v, pn=pn: v[2] == pn, pn))

    base = 'A (0,532)'
    print(f'\n{"subconjunto":16s} {"n":>4s} ' + ' '.join(f'{k:>14s}' for k in L))
    for nm, pick, _ in groups:
        ms = [m for m, v in lab.items() if pick(v) and all(m in x for x in L.values())]
        if not ms:
            continue
        row = []
        for k in L:
            row.append(sum(rr(L[k][m], lab[m][0]) for m in ms) / len(ms))
        print(f'{nm:16s} {len(ms):4d} ' + ' '.join(f'{x:14.5f}' for x in row))

    print('\ncomparaciones contra A, con IC bootstrap pareado por molecula:')
    rnd = random.Random(20261212)
    for nm, pick, _ in groups:
        ms = [m for m, v in lab.items() if pick(v) and all(m in x for x in L.values())]
        if len(ms) < 10:
            continue
        for k in L:
            if k == base:
                continue
            d = [rr(L[k][m], lab[m][0]) - rr(L[base][m], lab[m][0]) for m in ms]
            won = sum(1 for m in ms if L[k][m][:1] == [lab[m][0]]
                      and L[base][m][:1] != [lab[m][0]])
            lost = sum(1 for m in ms if L[base][m][:1] == [lab[m][0]]
                       and L[k][m][:1] != [lab[m][0]])
            bs = sorted(sum(d[rnd.randrange(len(d))] for _ in d) / len(d) for _ in range(BOOT))
            print(f'  {nm:16s} {k:16s} n={len(ms):4d} dMRR {sum(d) / len(d):+.5f} '
                  f'[{bs[int(.025 * BOOT)]:+.5f}, {bs[int(.975 * BOOT)]:+.5f}] '
                  f'| cabezas gana {won} pierde {lost}')

    # ---- leakage: GNPS384, the set C was calibrated on, against the clean 357 ----
    print('\n### fuga: las moleculas de calibracion (GNPS384) contra las 357 limpias ###')
    f = LAB / 'contraste_centrado_GNPS384_candidatas.parquet'
    if not f.exists():
        print('no encuentro el panel de calibracion:', f)
        return
    g = pd.read_parquet(f)
    print('columnas del panel de calibracion:', list(g.columns)[:10])
    col = next((c for c in ('inchikey14', 'metric_key', 'key', 'inchikey') if c in g.columns), None)
    if col is None and 'smiles' in g.columns:
        keys = {p7.mk(s) for s in g['smiles'].dropna().unique()}
    elif col:
        keys = {str(x)[:14] for x in g[col].dropna().unique()}
    else:
        print('no hay columna de clave ni de smiles: no puedo cruzar')
        return
    clean = {lab[m][0] for m, v in lab.items() if v[1] != 'np250'}
    npk = {lab[m][0] for m, v in lab.items() if v[1] == 'np250'}
    print(f'claves distintas en la calibracion: {len(keys)}')
    print(f'solape con las 357 limpias: {len(keys & clean)}')
    print(f'solape con np250:            {len(keys & npk)}')


if __name__ == '__main__':
    main()
