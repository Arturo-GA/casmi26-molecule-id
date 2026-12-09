"""Check independent-panel connectivity against the official MIST MSG training split."""
from hashlib import file_digest
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import tarfile

import pandas as pd

from formula_gate import HERE, ROOT, PANELS

sys.path.insert(0,str(ROOT/'exp03'))
from evaluate_rescues import metric_key


def main():
    archive = HERE/'models/msg_all.tar.gz'
    with archive.open('rb') as f:
        digest = file_digest(f, 'md5').hexdigest()
    if digest != '8548d0e658d747b96a79ae3213df1cdc':
        raise ValueError('Unexpected MIST experimental corpus')
    tables = {}
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            name = member.name.removeprefix('./')
            if not member.isfile() or not (name.endswith('/labels.tsv') or name.endswith('/splits/split.tsv')):
                continue
            basename = Path(name).name
            if basename in tables:
                raise ValueError('Ambiguous training labels or split')
            from io import BytesIO
            tables[basename] = pd.read_csv(BytesIO(tar.extractfile(member).read()),sep='\t',dtype=str,keep_default_na=False)
    labels = tables['labels.tsv'][['spec','smiles']]
    split = tables['split.tsv'][['name','split']]
    joined = split.merge(labels,left_on='name',right_on='spec',validate='one_to_one')
    if len(joined) != len(split):
        raise ValueError('Unmapped training rows')
    joined = joined[['smiles','split']].drop_duplicates()
    smiles = joined.smiles.unique()
    with Pool(4) as pool:
        keys = dict(zip(smiles,pool.imap(metric_key,smiles,chunksize=128),strict=True))
    joined['metric_key'] = joined.smiles.map(keys)
    sources = {s:set(g.metric_key.dropna()) for s,g in joined.groupby('split')}
    report = dict(source='https://zenodo.org/records/23303289', archive_md5=digest,
                  split_source_rows=len(split),unique_smiles=len(smiles),
                  failed_metric_smiles=int(sum(k is None for k in keys.values())),
                  canonical_structures_by_split={s:len(ks) for s,ks in sources.items()},panels={})
    for panel, source in PANELS.items():
        frame = pd.read_json(source/'labels.json')
        report['panels'][panel] = dict(queries=len(frame),overlap={s:
            sorted(frame.loc[frame.truth_metric_key.isin(ks),'molecule_id'].tolist()) for s,ks in sources.items()})
    dest = HERE/'results/mist_training_overlap.json'
    dest.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report['panels']),flush=True)


if __name__ == '__main__':
    main()
