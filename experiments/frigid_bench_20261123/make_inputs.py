"""FRIGID-BENCH: input table for the generator (no identities) and structures for the token-length model.

    .venv\\Scripts\\python.exe -X utf8 experiments\\frigid_bench_20261123\\make_inputs.py [N_PER_GROUP]
Variants per molecule: true (the true fingerprint: ceiling of the decoder), pred05 (bits our model gives p >= 0.5:
precise but few), top15 (the 1.5 x heavy-atom most probable bits: the rule closest to the truth).
Output: payload/gen_in.parquet (molecule_id, variant, formula, fp_bits) and payload/len_train_smiles.txt.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / 'experiments' / 'col_signals_20261120' / 'results'


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    d = pd.read_parquet(HERE / 'payload' / 'frigid_in.parquet')
    t = pd.read_parquet(HERE / 'private' / 'frigid_truth.parquet')
    m = d.merge(t[['molecule_id', 'group', 'true_bits']], on='molecule_id').sort_values('molecule_id')
    m = pd.concat([g.head(n) for _, g in m.groupby('group')])
    rows = []
    for r in m.itertuples(index=False):
        k = max(4, int(round(1.5 * r.heavy_atoms)))
        for variant, bits in (('true', list(r.true_bits)), ('pred05', list(r.fp_bits)), ('top15', list(r.fp_top[:k]))):
            rows.append(dict(molecule_id=r.molecule_id, variant=variant, formula=r.formula, fp_bits=[int(b) for b in bits]))
    out = pd.DataFrame(rows).sort_values(['variant', 'molecule_id'], key=lambda s: s.map({'true': 0, 'top15': 1, 'pred05': 2}) if s.name == 'variant' else s)
    out.to_parquet(HERE / 'payload' / 'gen_in.parquet', index=False)
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'normalized_smiles'])
    hold = {x.strip() for x in open(ROOT / 'experiments' / 'ice_ft_own_20261123' / 'payload' / 'holdout_ik14.txt') if x.strip()}
    sm = sm[~sm.inchikey14.isin(hold)].drop_duplicates('inchikey14')
    pick = sm.sample(n=min(30000, len(sm)), random_state=0).normalized_smiles
    (HERE / 'payload' / 'len_train_smiles.txt').write_text('\n'.join(pick) + '\n', encoding='utf-8')
    print('molecules', m.molecule_id.nunique(), m.group.value_counts().to_dict(), '| rows', len(out), '| heavy atoms median', float(m.heavy_atoms.median()),
          '| <=30 heavy atoms', int((m.heavy_atoms <= 30).sum()), '| structures for the length model', len(pick))


if __name__ == '__main__':
    main()
