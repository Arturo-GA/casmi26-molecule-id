"""EXP102: counts the hidden-test thread asked for, plus C's divergent heads against A and B.

Both replays of "A" are reported, because they are not the same file:
  A arm1   = exp100/out/w_base/submission_arm1.csv   (Codex's baseline, 0.655002 on the 607)
  A final  = exp100/out/w_base/submission.csv        (the 0.532 replay, 0.644917)
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / 'exp101'))
import p7  # noqa: E402

TRAIN = R / 'exp92/np_input/comp/train.parquet'
SRC = {
    'A arm1': R / 'exp100/out/w_base/submission_arm1.csv',
    'A final': R / 'exp100/out/w_base/submission.csv',
    # B's own arm1: w_nostrat has the same two arms ("arm1", "tail_only") in its layers_log, so the
    # file comparable to A arm1 is this one, not w_nostrat/submission.csv.
    'B arm1': R / 'exp100/out/w_nostrat/submission_arm1.csv',
    'B final': R / 'exp100/out/w_nostrat/submission.csv',
    'C cartera': R / 'investigacion/codex/laboratorio/panel607_cartera_notebook.csv',
}


def lists_of(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [p7.mk(x) for x in s.split(';')][:25] for m, s in d.iloc[:, :2].values}


def train_keys():
    for col in ('inchikey14', 'inchikey', 'smiles'):
        try:
            s = pd.read_parquet(TRAIN, columns=[col])[col].dropna()
        except Exception:
            continue
        print(f'train.parquet: columna «{col}», {len(s)} filas')
        if col == 'smiles':
            return {p7.mk(x) for x in s.unique()}
        return {str(x)[:14] for x in s.unique()}
    raise SystemExit('no encuentro una columna de clave en train.parquet')


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    L = {k: lists_of(p) for k, p in SRC.items() if p.exists()}
    tk = train_keys()
    print(f'claves distintas en train: {len(tk)}\n')

    def rr(keys, t):
        return 1. / (keys.index(t) + 1) if t in keys else 0.

    print('(b) MRR segun si la verdad esta en train o no')
    hdr = f'{"subconjunto":24s} {"n":>4s} ' + ' '.join(f'{k:>10s}' for k in L)
    print(hdr)
    for grp, pick in (('limpias', lambda v: v[1] != 'np250'), ('np250', lambda v: v[1] == 'np250')):
        for tag, want in (('verdad EN train', True), ('verdad fuera de train', False)):
            ms = [m for m, v in lab.items()
                  if pick(v) and all(m in x for x in L.values()) and ((v[0] in tk) == want)]
            if not ms:
                print(f'{grp + " / " + tag:24s} {0:4d}')
                continue
            vals = [sum(rr(L[k][m], lab[m][0]) for m in ms) / len(ms) for k in L]
            print(f'{grp + " / " + tag:24s} {len(ms):4d} ' + ' '.join(f'{v:10.5f}' for v in vals))

    print('\n(c) MRR por subpanel')
    print(hdr)
    for pn in ('ciead', 'rypar', 'myco', 'mfsa', 'mycoext', 'np250'):
        ms = [m for m, v in lab.items() if v[2] == pn and all(m in x for x in L.values())]
        if not ms:
            continue
        vals = [sum(rr(L[k][m], lab[m][0]) for m in ms) / len(ms) for k in L]
        print(f'{pn:24s} {len(ms):4d} ' + ' '.join(f'{v:10.5f}' for v in vals))

    print('\n(d) cabezas divergentes de C')
    for base in ('A arm1', 'A final', 'B arm1', 'B final'):
        if base not in L:
            continue
        print(f'\n  C contra {base}:')
        for grp, pick in (('limpias', lambda v: v[1] != 'np250'),
                          ('np250', lambda v: v[1] == 'np250')):
            ms = [m for m, v in lab.items() if pick(v) and all(m in x for x in L.values())
                  and L['C cartera'][m][:1] != L[base][m][:1]]
            if not ms:
                print(f'    {grp:9s} 0 cabezas distintas')
                continue
            c_ok = sum(1 for m in ms if L['C cartera'][m][:1] == [lab[m][0]])
            b_ok = sum(1 for m in ms if L[base][m][:1] == [lab[m][0]])
            print(f'    {grp:9s} n={len(ms):3d} | acierta solo C {c_ok} | solo {base} {b_ok} '
                  f'| ninguna {len(ms) - c_ok - b_ok}')
            per = {}
            for m in ms:
                d = per.setdefault(lab[m][2], [0, 0, 0])
                d[0] += 1
                d[1] += L['C cartera'][m][:1] == [lab[m][0]]
                d[2] += L[base][m][:1] == [lab[m][0]]
            for pn, d in sorted(per.items()):
                print(f'       {pn:9s} n={d[0]:3d} | C {d[1]:3d} | {base} {d[2]:3d} '
                      f'| ninguna {d[0] - d[1] - d[2]}')


if __name__ == '__main__':
    main()
