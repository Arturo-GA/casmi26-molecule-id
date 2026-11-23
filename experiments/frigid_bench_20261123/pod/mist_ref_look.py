"""FRIGID-BENCH / MIST: look at the layout of the public reference data (compact cache and raw MassSpecGym files)."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

R = Path('/workspace/mist/ref')
for name in ('msg', 'canopus'):
    c = R / f'x_{name}_compact' / 'data' / 'compact' / name
    for split in ('test', 'val', 'train'):
        d = c / split
        files = sorted(p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file())
        print(f'== {name} {split}: {len(files)} files', files[:14])
        man = d / 'manifest.json'
        if man.exists():
            j = json.loads(man.read_text())
            print('   manifest:', json.dumps(j)[:900])
        part = sorted(d.glob('part_*'))
        if part and split == 'test':
            for f in sorted(part[0].glob('*.npy')):
                x = np.load(f, allow_pickle=True, mmap_mode=None)
                print('   ', f.name, x.dtype, x.shape, '| first', str(x[0])[:150].replace('\n', ' '))
for name in ('msg_all', 'canopus_all'):
    d = R / f'x_{name}' / 'data' / name
    lab = pd.read_csv(d / 'labels.tsv', sep='\t')
    print(f'== {name} labels', lab.shape, lab.columns.tolist())
    print(lab.head(3).to_string())
    for c in ('ionization', 'instrument'):
        if c in lab.columns:
            print('   ', c, lab[c].value_counts().head(8).to_dict())
    for sp in sorted((d / 'splits').rglob('*')):
        if sp.is_file():
            s = pd.read_csv(sp, sep='\t')
            print('   split file', sp.relative_to(d).as_posix(), s.shape, s.columns.tolist(), s.iloc[:, -1].value_counts().to_dict())
    with h5py.File(d / 'spec_files.hdf5', 'r') as h:
        keys = list(h.keys())
        print('   spec_files keys', len(keys), keys[:3])
        v = h[keys[0]][()]
        print('   first entry type', type(v), str(v)[:600])
    with h5py.File(d / 'subformulae' / 'no_subform.hdf5', 'r') as h:
        keys = list(h.keys())
        print('   subformulae keys', len(keys), keys[:4])
        v = h[keys[0]][()]
        print('   first entry', str(v)[:900])
