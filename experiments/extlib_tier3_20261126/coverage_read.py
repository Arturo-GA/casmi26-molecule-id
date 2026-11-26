"""E2 / EXTLIB-T3: lectura de cobertura (descriptiva, no decide). Cuantas verdades de cada panel tienen alguna referencia en
MassBank B1 (cualquier modo / mismo modo que algun espectro), frente a las 'alcanzables' de la corrida (dentro de la ventana de
precursor de cell_29). Tambien: verdades de R10b presentes en train. Escrito el 26-nov-2026 despues de la corrida principal.

    .venv/Scripts/python.exe -I -B -X utf8 experiments/extlib_tier3_20261126/coverage_read.py
"""
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = HERE / 'runs/20261126T020840Z_main'
R10B = ROOT / 'experiments/r10b_external_np_0501'
MB = ROOT / '.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet'
TRAIN = ROOT / 'data/train.parquet'

mb = pd.read_parquet(MB, columns=['inchikey', 'ion_mode', 'smiles', 'is_casmi_subset'])
mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna() & mb.inchikey.notna()]
mb['k'] = mb.inchikey.astype(str).str[:14]
mb['mode'] = [1 if 'pos' in str(x).lower() else -1 for x in mb.ion_mode]
any_mode = set(mb.k)
by_mode = {m: set(mb.k[mb['mode'] == m]) for m in (1, -1)}

lab = pd.DataFrame(json.load(open(R10B / 'panel/labels/all_labels.json', encoding='utf-8')))
q = pd.read_parquet(R10B / 'panel/inference/queries.parquet', columns=['molecule_id', 'ionization_mode'])
modes = q.groupby('molecule_id').ionization_mode.agg(lambda s: {1 if 'pos' in str(x).lower() else -1 for x in s}).to_dict()
t10 = pd.read_csv(RUN / 'r10b_molecules.csv').set_index('molecule_id')
train_keys = set(pq.read_table(TRAIN, columns=['inchikey14']).to_pandas().inchikey14.dropna())

out = {}
r = dict(molecules=len(lab), truth_in_massbank_any_mode=int(lab.plain_key.isin(any_mode).sum()),
         truth_in_massbank_same_mode=int(sum(any(k in by_mode[m] for m in modes[mid]) for mid, k in zip(lab.molecule_id, lab.plain_key))),
         reachable_in_window=int(t10.reachable.sum()), truth_in_train=int(lab.plain_key.isin(train_keys).sum()))
for s in ('natural_product',):
    sub = lab[lab.np_status == s]
    r[f'{s}_molecules'] = len(sub)
    r[f'{s}_truth_in_massbank_any_mode'] = int(sub.plain_key.isin(any_mode).sum())
out['r10b'] = r
for name, f in (('np_examples', 'np_molecules.csv'), ('enveda180', 'e180_molecules.csv')):
    d = pd.read_csv(RUN / f)
    out[name] = dict(molecules=len(d), truth_in_massbank_any_mode=int(d.inchikey14.isin(any_mode).sum()),
                     reachable_in_window=int(d.reachable.sum()))
out['massbank_b1_unique_inchikey14'] = len(any_mode)
print(json.dumps(out, indent=1))
(HERE / 'coverage_read.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
