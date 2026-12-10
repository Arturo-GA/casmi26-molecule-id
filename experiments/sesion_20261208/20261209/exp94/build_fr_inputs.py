"""EXP94 (H2, FRNet seed ensemble): substitute inputs for taeyangg4's fr_train_clean_v1.py, built from what we have.
  data/derived/structure_keys.parquet   from train.parquet: normalized_smiles, inchikey14, metric_ik14 (metric_key), n_spectra
                                        WITHOUT the 357 panel truths and the 250 enveda-np-examples (by metric key)
  data/derived/structdb_v1/entries.parquet  from the .531 candidate pool (casmi26-v2-pool pool_meta): source v2pool
  runs/20261104_h54_s2/pool_chem/pool_chemistry.json  {} (not available)
Run inside the Kaggle image (rdkit 2026.03): python build_fr_inputs.py <repo dir> <casmi dir>"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

REPO, CASMI = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(CASMI / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402

TRAIN = REPO / 'data/raw/train.parquet'
POOL = Path('/kaggle/input/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet')
LABELS = ['exp03/panel/labels.json', 'exp03/panel/ciead/labels.json', 'exp07/myco_panel/labels.json', 'exp29/labels.json',
          'exp83/panel/labels.json', 'exp92/labels.json']


def mk(chunk):
    out = []
    for s in chunk:
        try:
            out.append(metric_key(s))
        except Exception:
            out.append(None)
    return out


def main():
    excl = set()
    for f in LABELS:
        excl |= {r['truth_metric_key'] for r in json.loads((CASMI / f).read_bytes())}
    t = pq.read_table(TRAIN, columns=['normalized_smiles', 'inchikey14']).to_pandas()
    sk = t.groupby('normalized_smiles').agg(inchikey14=('inchikey14', 'first'), n_spectra=('inchikey14', 'size')).reset_index()
    sm = sk.normalized_smiles.tolist()
    with Pool(14) as p:
        keys = [k for part in p.imap(mk, [sm[i:i + 2000] for i in range(0, len(sm), 2000)]) for k in part]
    sk['metric_ik14'] = keys
    n0 = len(sk)
    drop = sk.metric_ik14.isin(excl)
    sk = sk[~drop].reset_index(drop=True)
    d = REPO / 'data/derived'; (d / 'structdb_v1').mkdir(parents=True, exist_ok=True)
    sk.to_parquet(d / 'structure_keys.parquet', index=False)
    pool = pq.read_table(POOL, columns=['key', 'smiles', 'formula', 'mass']).to_pandas()
    pool = pool[~pool.key.isin(excl)]
    pd.DataFrame(dict(source='v2pool', smiles=pool.smiles, formula=pool.formula, mass=pool.mass, std_ik14=pool.key)).to_parquet(
        d / 'structdb_v1/entries.parquet', index=False)
    pc = REPO / 'runs/20261104_h54_s2/pool_chem'; pc.mkdir(parents=True, exist_ok=True)
    (pc / 'pool_chemistry.json').write_text('{}')
    print(json.dumps(dict(smiles=n0, excluded_smiles=int(drop.sum()), kept=len(sk), excl_keys=len(excl),
                          metric_none=int(sk.metric_ik14.isna().sum()), structdb=len(pool))))


if __name__ == '__main__':
    main()
