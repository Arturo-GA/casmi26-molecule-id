"""S5: is the adduct-set signal chemistry (transferable across libraries) or an enveda-180 artefact?

Train structure -> P(adduct observed) on different source libraries and test on the 250 natural-product
examples (never used for fitting) and, for reference, across libraries. Descriptive. GPU interpreter.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
R = Path(__file__).resolve().parent / 'results'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
FLAGS = {'has_MmH': '[M-H]-', 'has_FA': '[M+CH2O2-H]-', 'has_Na': '[M+Na]+', 'has_NH4': '[M+NH4]+', 'has_K': '[M+K]+',
         'has_MH': '[M+H]+', 'has_H2O': '[M-H2O+H]+'}


def main():
    torch.manual_seed(0)
    df = pq.read_table(ROOT / 'data/train.parquet', columns=['ingest_lib', 'inchikey14', 'adduct']).to_pandas()
    meta = pd.read_parquet(R / 'struct_meta.parquet')
    fp = np.load(R / 'struct_fp.npy')
    ds = np.clip(np.nan_to_num(np.load(R / 'struct_desc.npy'), nan=0.0, posinf=0.0, neginf=0.0), -1e4, 1e4)
    idx = pd.Series(np.arange(len(meta)), index=meta.inchikey14.values)
    print(df.groupby('ingest_lib').inchikey14.nunique().to_string())
    lab = {}
    for lib, g in df.groupby('ingest_lib'):
        ct = pd.crosstab(g.inchikey14, g.adduct)
        y = pd.DataFrame({f: (ct[a] > 0).astype(np.float32) if a in ct else 0.0 for f, a in FLAGS.items()}, index=ct.index)
        lab[lib] = y
        print(lib, len(y), y.mean().round(3).to_dict())
    np_keys = set(lab['enveda-np-examples'].index)
    mu, sd = ds.mean(0), ds.std(0) + 1e-6
    X = torch.tensor(np.concatenate([np.clip((ds - mu) / sd, -6, 6), fp.astype(np.float32)], 1), device=DEV)

    def fit(libs):
        ys = pd.concat([lab[l] for l in libs])
        ys = ys[~ys.index.isin(np_keys)]
        rows = torch.tensor(idx[ys.index].values, device=DEV)
        Y = torch.tensor(ys.values, device=DEV)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 1024), torch.nn.SiLU(), torch.nn.Dropout(0.3),
                                  torch.nn.Linear(1024, 512), torch.nn.SiLU(), torch.nn.Dropout(0.3),
                                  torch.nn.Linear(512, len(FLAGS))).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
        for _ in range(12):
            net.train()
            perm = torch.randperm(len(rows), device=DEV)
            for i in range(0, len(perm), 1024):
                b = perm[i:i + 1024]
                opt.zero_grad()
                torch.nn.functional.binary_cross_entropy_with_logits(net(X[rows[b]]), Y[b]).backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            return net(X).cpu().numpy()

    out = {}
    tests = {'np_examples': lab['enveda-np-examples']}
    for name, libs in (('e180', ['enveda-180']), ('pluskal_ms2', ['pluskal_ms2']), ('gnps', ['gnps']),
                       ('e180+pluskal', ['enveda-180', 'pluskal_ms2']), ('e180+pluskal+gnps', ['enveda-180', 'pluskal_ms2', 'gnps'])):
        P = fit(libs)
        rec = {}
        for tn, ty in tests.items():
            r = idx[ty.index].values
            rec[tn] = {f: (round(float(roc_auc_score(ty[f].values, P[r, j])), 3) if 0 < ty[f].sum() < len(ty) else None)
                       for j, f in enumerate(FLAGS)}
        out[name] = rec
        print('TRAIN', name, json.dumps(rec))
    (R / 's5_adduct_crosslib.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
