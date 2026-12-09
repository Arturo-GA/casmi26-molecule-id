"""EXP92: the 250 public Enveda NP examples (train.parquet, ingest_lib=enveda-np-examples) as a blind replay panel.

They are the closest thing to the hidden test (Enveda extracts, timsTOF, 16 % negative-only, 24 % alkaloids).
Writes
  np_input/blind/casmi_blind_panel.parquet + blind_manifest.json   (test.parquet schema, ids BT_<20 hex>)
  np_input/comp/{train,test}.parquet + sample_submission.csv        (train WITHOUT the NP examples: no self-match)
  labels.json                                                        (molecule_id, smiles, truth_metric_key)
"""
import hashlib, json, sys
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402

COMP = Path(r'C:\casmi_data\competitions\enveda-CASMI26-molecule-id-mass-spectra')
TEST_COLS = pq.ParquetFile(COMP / 'test.parquet').schema_arrow.names


def main():
    out = HERE / 'np_input'
    (out / 'blind').mkdir(parents=True, exist_ok=True); (out / 'comp').mkdir(exist_ok=True)
    tr = pq.read_table(COMP / 'train.parquet')
    is_np = pc.equal(tr['ingest_lib'], 'enveda-np-examples')
    np_ = tr.filter(is_np).to_pandas()
    pq.write_table(tr.filter(pc.invert(is_np)), out / 'comp' / 'train.parquet', compression='zstd')
    for f in ('test.parquet', 'sample_submission.csv'):
        (out / 'comp' / f).write_bytes((COMP / f).read_bytes())
    mids = {k: 'BT_' + hashlib.sha256(('np92|' + k).encode()).hexdigest()[:20] for k in sorted(np_.inchikey14.unique())}
    np_['molecule_id'] = np_.inchikey14.map(mids)
    np_['spectrum_id'] = ['S92_%06d' % i for i in range(len(np_))]
    if 'base_peak_intensity' not in np_:
        np_['base_peak_intensity'] = 1.0
    panel = np_[TEST_COLS]
    p = out / 'blind' / 'casmi_blind_panel.parquet'
    panel.to_parquet(p, index=False)
    man = dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(), molecules=int(panel.molecule_id.nunique()), spectra=int(len(panel)))
    (out / 'blind' / 'blind_manifest.json').write_text(json.dumps(man, indent=2) + '\n')
    smi = np_.groupby('molecule_id').normalized_smiles.first()
    labels = [dict(molecule_id=m, smiles=s, truth_metric_key=metric_key(s)) for m, s in smi.items()]
    (HERE / 'labels.json').write_text(json.dumps(labels, indent=1))
    print(man, 'train rows kept', tr.num_rows - len(np_), 'missing keys', sum(l['truth_metric_key'] is None for l in labels))


if __name__ == '__main__':
    main()
