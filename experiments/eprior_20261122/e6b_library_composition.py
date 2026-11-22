"""E6b: how much natural-product chemistry is there in each library?  (supports the reading of E6)
For enveda-180, enveda-np-examples, the other train molecules and the visible test: share of molecules whose metric
key is in COCONUT and distribution of the RDKit NP-likeness score.

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/eprior_20261122/e6b_library_composition.py
Output: results/e6b_library_composition.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDConfig, RDLogger

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
ROOT = HERE.parents[1]
SRC = HERE.parent / 'col_signals_20261120' / 'results'
sys.path.insert(0, os.path.join(RDConfig.RDContribDir, 'NP_Score'))
import npscorer  # noqa: E402

RDLogger.DisableLog('rdApp.*')


def main():
    sm = pd.read_parquet(SRC / 'struct_meta.parquet').drop_duplicates('inchikey14')
    cat = pd.read_parquet(ROOT / 'experiments/r35_open_retrieval/catalogue/representations.parquet', columns=['key', 'source'])
    coco = set(cat.key[(cat.source.values & 2) > 0])
    fs = npscorer.readNPModel()
    npl = np.full(len(sm), np.nan)
    for i, s in enumerate(sm.normalized_smiles.values):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is not None:
            npl[i] = npscorer.scoreMol(m, fs)
    sm['npl'] = npl
    sm['coconut'] = sm.inchikey14.isin(coco).values
    groups = {
        'enveda-180': sm.in_enveda180.values,
        'enveda-np-examples': sm.in_np_examples.values,
        'other train sources': ~sm.in_enveda180.values & ~sm.in_np_examples.values,
    }
    # visible test molecules, if the table of the stage test is available
    res = {}
    for name, m in groups.items():
        S = sm[m]
        v = S.npl.dropna().values
        r = dict(n=int(len(S)), in_coconut=int(S.coconut.sum()), share_coconut=float(S.coconut.mean()),
                 npl_median=float(np.median(v)), npl_p10=float(np.percentile(v, 10)), npl_p90=float(np.percentile(v, 90)),
                 share_npl_ge_0=float((v >= 0).mean()), share_npl_ge_1=float((v >= 1).mean()),
                 n_npl_ge_1=int((v >= 1).sum()), n_npl_ge_0=int((v >= 0).sum()))
        res[name] = r
        print(f"{name:22s} n={r['n']:7d} | in COCONUT {r['in_coconut']:6d} ({100 * r['share_coconut']:5.2f} %) | NPL median {r['npl_median']:+.2f} "
              f"p10 {r['npl_p10']:+.2f} p90 {r['npl_p90']:+.2f} | NPL>=0 {r['n_npl_ge_0']:6d} ({100 * r['share_npl_ge_0']:5.2f} %) | "
              f"NPL>=1 {r['n_npl_ge_1']:6d} ({100 * r['share_npl_ge_1']:5.2f} %)")
    sm[['inchikey14', 'npl', 'coconut']].to_parquet(OUT / 'e6b_struct_npl.parquet', index=False)
    (OUT / 'e6b_library_composition.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
