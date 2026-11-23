# ICE-FT, pod side: split labels.tsv into N parts (by molecule) so the generator can run in parallel and restart
# part by part (predict_gen has no resume).   python split_labels.py DATASET_NAME N
import hashlib
import sys
from pathlib import Path

import pandas as pd

name, n = sys.argv[1], int(sys.argv[2])
d = Path('data/spec_datasets') / name
df = pd.read_csv(d / 'labels.tsv', sep='\t')
part = df.inchikey.map(lambda s: int(hashlib.blake2b(s.encode(), digest_size=8).hexdigest(), 16) % n)
for p in range(n):
    df[part == p].to_csv(d / f'labels_p{p:02d}.tsv', sep='\t', index=False)
print('parts', n, '| rows per part', part.value_counts().sort_index().tolist())
