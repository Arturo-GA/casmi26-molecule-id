"""EXP89 step 1: per-candidate feature table for the 357 panel queries (top-25 of the .531 base).

Features: .531 frozen evidence (baseline/main/prefusion/engine2/pubchem ranks, ICEBERG, GLACIER,
library_max) + native FRNet logit (exp53 replicate, CPU) + within-query relatives. Label = metric key
equals the truth (evaluation/training target only).
"""
import json, sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402
sys.path.insert(0, str(ROOT / 'exp53'))
import replicate as R  # noqa: E402

canonical = lru_cache(maxsize=None)(metric_key)
torch.set_num_threads(14)
SOURCES = {
    'rypar': ('exp03/panel/labels.json', 'exp03/panel/blind/casmi_blind_panel.parquet', 'exp03/base531/results/frozen_candidate_evidence.parquet'),
    'ciead': ('exp03/panel/ciead/labels.json', 'exp03/panel/ciead/blind/casmi_blind_panel.parquet', 'exp03/base531/ciead/results/frozen_candidate_evidence.parquet'),
    'myco': ('exp07/myco_panel/labels.json', 'exp07/myco_panel/blind/casmi_blind_panel.parquet', 'exp07/base531/results/frozen_candidate_evidence.parquet'),
    'mfsa': ('exp29/labels.json', 'exp83/replay/upload/casmi_blind_panel.parquet', 'exp87/p63_out/frozen_candidate_evidence.parquet'),
    'mycoext': ('exp83/panel/labels.json', 'exp83/replay/upload/casmi_blind_panel.parquet', 'exp87/p63_out/frozen_candidate_evidence.parquet'),
}
NUM = ['baseline_rank', 'main_rank', 'prefusion_rank', 'engine2_rank', 'pubchem_rank', 'ice', 'gl', 'library_max']


def main():
    scope, ff, nets, cfg = R.notebook_functions()
    parts = []
    for name, (lab_f, sp_f, ev_f) in SOURCES.items():
        lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / lab_f).read_bytes())}
        ev = pd.read_parquet(ROOT / ev_f)
        ev = ev[ev.molecule_id.isin(set(lab)) & ev.baseline_rank.between(1, 25)].copy()
        sp = pd.read_parquet(ROOT / sp_f)
        sp = sp[sp.molecule_id.isin(set(lab))]
        views = scope['_f3_spectra'](sp)
        fr = []
        for mid, g in ev.groupby('molecule_id', sort=False):
            smi = g.smiles.tolist()
            v = views.get(mid, [])
            vals = []
            if v:
                for j in range(0, len(smi), 8):
                    out, _, _ = scope['_f3_score_list'](ff, nets, v, smi[j:j + 8])
                    vals.extend(float(z) if np.isfinite(z) else np.nan for z in out[0])
            else:
                vals = [np.nan] * len(smi)
            fr.append(pd.Series(vals, index=g.index))
        ev['frnet'] = pd.concat(fr)
        ev['panel'] = name
        ev['label'] = [k == lab[m] for k, m in zip(ev.metric_key, ev.molecule_id)]
        parts.append(ev)
        print(name, ev.molecule_id.nunique(), len(ev), 'truth in top25', int(ev.groupby('molecule_id').label.any().sum()), flush=True)
    D = pd.concat(parts, ignore_index=True)
    for c in ('frnet', 'ice', 'gl'):
        g = D.groupby('molecule_id')[c]
        D[c + '_rel'] = D[c] - g.transform('max')
        D[c + '_rk'] = g.rank(ascending=False, method='min')
        D[c + '_nan'] = D[c].isna().astype(int)
    D.to_parquet(HERE / 'features.parquet', index=False)
    print(D.shape)


if __name__ == '__main__':
    main()
