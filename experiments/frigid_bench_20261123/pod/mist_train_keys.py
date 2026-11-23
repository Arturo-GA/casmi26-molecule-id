"""FRIGID-BENCH / MIST: which structures did the public checkpoints see with REAL spectra? Unique first InChIKey
blocks of the public MassSpecGym and NPLIB1 label files with their split (public data; no identities of ours)."""
from pathlib import Path

import pandas as pd

R = Path('/workspace/mist/ref')
out = []
d = R / 'x_msg_all' / 'data' / 'msg_all'
lab = pd.read_csv(d / 'labels.tsv', sep='\t')
sp = pd.read_csv(d / 'splits' / 'split.tsv', sep='\t')
m = lab.merge(sp, left_on='spec', right_on='name')
g = m.groupby(['inchikey', 'split']).agg(n=('spec', 'size'), smiles=('smiles', 'first')).reset_index()
g['source'] = 'msg'
out.append(g)
d = R / 'x_canopus_all' / 'data' / 'canopus_all'
lab = pd.read_csv(d / 'labels.tsv', sep='\t')
sp = pd.read_csv(d / 'splits' / 'source_splits' / 'canopus_hplus_100_0.tsv', sep='\t')
m = lab.merge(sp, left_on='spec', right_on='name', how='left')
m['split'] = m['split'].fillna('unused')
m['inchikey'] = m.inchikey.str[:14]
g = m.groupby(['inchikey', 'split']).agg(n=('spec', 'size'), smiles=('smiles', 'first')).reset_index()
g['source'] = 'canopus'
out.append(g)
o = pd.concat(out, ignore_index=True)
o.to_parquet('/workspace/mist/io/mist_ref_keys.parquet', index=False)
print(o.groupby(['source', 'split']).inchikey.nunique().to_dict(), '| rows', len(o))
