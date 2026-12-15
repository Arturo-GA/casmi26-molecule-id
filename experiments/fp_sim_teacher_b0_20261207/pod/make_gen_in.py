"""B0, pod side: FRIGID inputs from one arm's fingerprint probabilities.

  python make_gen_in.py --npz io/fp_M.npz --formulas in/panel_formulas.parquet --variant M --panels P1,P1b --out io/gen_in_M.parquet [--limit 100]
Input bits = the K most probable bits with K = rounded sum of the probabilities (frigid_bench addendum C). Panel = the
prefix of the molecule id (P1, P1b, P2, P3); --limit keeps the first N molecule ids of each panel. No identities here.
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--formulas', required=True)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--panels', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    z = np.load(a.npz)
    fm = pd.read_parquet(a.formulas).query("tag == 'true'").set_index('molecule_id').formula
    want = set(a.panels.split(','))
    rows = []
    for i, mid in enumerate(z['molecule_id']):
        pan = str(mid).rsplit('_', 1)[0]
        if pan not in want or not bool(z['ok'][i]):
            continue
        p = z['p_spec'][i].astype(np.float32)
        k = max(1, int(round(float(p.sum()))))
        bits = np.argsort(-p, kind='stable')[:k]
        rows.append(dict(molecule_id=str(mid), panel=pan, variant=a.variant, formula=fm[mid], fp_bits=sorted(int(b) for b in bits)))
    d = pd.DataFrame(rows).sort_values('molecule_id').reset_index(drop=True)
    if a.limit:
        d = d.groupby('panel', sort=False).head(a.limit).reset_index(drop=True)
    d.to_parquet(a.out, index=False)
    print('rows', len(d), '| by panel', d.panel.value_counts().to_dict(), '| bits per molecule median', float(d.fp_bits.map(len).median()),
          '| molecules without a reading', int(sum(1 for i, m in enumerate(z['molecule_id']) if str(m).rsplit('_', 1)[0] in want and not z['ok'][i])))


if __name__ == '__main__':
    main()
