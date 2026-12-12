"""EXP102: instrument census per subpanel, then C vs B and C vs arm1 split timsTOF / not timsTOF.

Where the data comes from, so the split is auditable: exp100/out/w_base/effective_query_spectra.parquet
holds the panel's own spectra with instrument_type (1729 rows for 607 molecules), and
exp92/np_input/comp/test.parquet holds the 400 visible-test spectra with the same field.

A molecule is counted as timsTOF when ANY of its spectra says timsTOF, and that choice is reported,
because a molecule with spectra from two instruments would otherwise be silently assigned.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / 'exp101'))
import p7  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
SPEC = R / 'exp100/out/w_base/effective_query_spectra.parquet'
TEST = R / 'exp92/np_input/comp/test.parquet'
F = {
    'arm1': R / 'exp100/out/w_base/submission_arm1.csv',
    'B': R / 'exp100/out/w_nostrat/submission_arm1.csv',
    'C': R / 'investigacion/codex/laboratorio/panel607_cartera_notebook.csv',
}
BOOT = 4000


def lists_of(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: [p7.mk(x) for x in s.split(';')][:25] for m, s in d.iloc[:, :2].values}


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    sp = pd.read_parquet(SPEC, columns=['molecule_id', 'instrument_type'])
    print(f'{len(sp)} espectros para {sp.molecule_id.nunique()} moleculas del panel')

    inst = {}
    for m, g in sp.groupby('molecule_id'):
        inst[m] = sorted(set(str(x) for x in g.instrument_type))
    mixtas = [m for m, v in inst.items() if len(v) > 1]
    print(f'moleculas con mas de un instrumento: {len(mixtas)}')

    print('\n--- instrumentos por subpanel ---')
    for pn in ('ciead', 'rypar', 'myco', 'mfsa', 'mycoext', 'np250'):
        ms = [m for m, v in lab.items() if v[2] == pn and m in inst]
        c = Counter(x for m in ms for x in inst[m])
        print(f'  {pn:9s} n={len(ms):4d} | ' + ' | '.join(f'{k} {v}' for k, v in c.most_common()))

    print('\n--- instrumentos del test visible ---')
    t = pd.read_parquet(TEST, columns=['molecule_id', 'instrument_type'])
    ct = Counter(str(x) for x in t.instrument_type)
    print(f'  {len(t)} espectros, {t.molecule_id.nunique()} moleculas | '
          + ' | '.join(f'{k} {v}' for k, v in ct.most_common()))
    tmol = {m: sorted(set(str(x) for x in g.instrument_type))
            for m, g in t.groupby('molecule_id')}
    tt = sum(1 for v in tmol.values() if any('tims' in x.lower() for x in v))
    print(f'  moleculas del test con algun espectro timsTOF: {tt} de {len(tmol)}')

    def es_tims(m):
        return any('tims' in x.lower() for x in inst.get(m, []))

    L = {k: lists_of(p) for k, p in F.items()}
    rnd = random.Random(20261212)

    def rr(keys, t_):
        return 1. / (keys.index(t_) + 1) if t_ in keys else 0.

    print('\n--- comparaciones en limpias, por tipo de instrumento ---')
    for base, top in (('B', 'C'), ('arm1', 'C'), ('arm1', 'B')):
        print(f'\n  {top} frente a {base}:')
        for tag, want in (('timsTOF', True), ('no timsTOF', False)):
            ms = [m for m, v in lab.items() if v[1] != 'np250' and m in inst
                  and es_tims(m) == want and all(m in x for x in L.values())]
            if not ms:
                print(f'    {tag:11s} n=0')
                continue
            d = [rr(L[top][m], lab[m][0]) - rr(L[base][m], lab[m][0]) for m in ms]
            div = [m for m in ms if L[base][m][:1] != L[top][m][:1]]
            w = sum(1 for m in div if L[top][m][:1] == [lab[m][0]])
            l = sum(1 for m in div if L[base][m][:1] == [lab[m][0]])
            bs = sorted(sum(d[rnd.randrange(len(d))] for _ in d) / len(d) for _ in range(BOOT))
            print(f'    {tag:11s} n={len(ms):4d} | {base} '
                  f'{sum(rr(L[base][m], lab[m][0]) for m in ms) / len(ms):.5f} -> C '
                  f'{sum(rr(L[top][m], lab[m][0]) for m in ms) / len(ms):.5f} | '
                  f'delta {sum(d) / len(d):+.5f} [{bs[int(.025 * BOOT)]:+.5f}, '
                  f'{bs[int(.975 * BOOT)]:+.5f}] | cabezas {len(div)} ({w} a {top}, {l} a {base})')


if __name__ == '__main__':
    main()

