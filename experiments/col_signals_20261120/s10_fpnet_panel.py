"""S10: increment of the adduct-set likelihood over the REAL public FPNet on natural products.

Base = cached scores of the public fold-safe FPNet (dmitriigluzdov/casmi26-fold-safe-fpnet, fold-0 model: trained
without the 250 natural-product panel molecules) for the candidates of each panel molecule that are in the public
candidate pool and whose identity key is published. Added signal = log-likelihood of the observed adduct set under
a forward model (structure -> adducts) that never saw the panel molecules.

    .cache\\casmi-gpu\\Scripts\\python.exe -I -B experiments\\col_signals_20261120\\s10_fpnet_panel.py
Output: results/s10_fpnet_panel.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

HERE = Path(__file__).resolve().parent
R = HERE / 'results'
ROOT = HERE.parents[1]
EXT = ROOT / 'research' / 'external' / 'fold_safe_fpnet_meta'
sys.path.insert(0, str(HERE))
import s1_observables as OBS  # noqa: E402
from s3_increment import hsplit, keep_flag  # noqa: E402

DEV = 'cuda'
FL = ['has_MmH', 'has_FA', 'has_Na', 'has_NH4', 'has_K', 'has_Cl', 'has_MH']
AD = {'has_MmH': '[M-H]-', 'has_FA': '[M+CH2O2-H]-', 'has_Na': '[M+Na]+', 'has_NH4': '[M+NH4]+', 'has_K': '[M+K]+',
      'has_Cl': '[M+Cl]-', 'has_MH': '[M+H]+'}
LAMS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]


def main():
    torch.manual_seed(0)
    sm = pd.read_parquet(R / 'struct_meta.parquet')
    pm = pd.read_parquet(R / 'pool_meta.parquet')
    nT = len(sm)
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    uidx = pd.Series(np.arange(len(ukey)), index=ukey)
    uidx = uidx[~uidx.index.duplicated()]
    U_fp = np.concatenate([np.load(R / 'struct_fp.npy'), np.load(R / 'pool_fp.npy')])
    U_ds = np.concatenate([np.load(R / 'struct_desc.npy'), np.load(R / 'pool_desc.npy')])
    U_ds = np.clip(np.nan_to_num(U_ds, nan=0.0, posinf=0.0, neginf=0.0), -1e4, 1e4)
    skey = np.where(sm.scaffold.values == '', sm.inchikey14.values, sm.scaffold.values)
    h = np.array([hsplit(k) for k in skey])
    idx = pd.Series(np.arange(nT), index=sm.inchikey14.values)
    is_np = sm.in_np_examples.values
    fit_ok = ~is_np                      # panel molecules never used; every other train molecule may be
    sp = pd.read_parquet(R / 'enveda_spectra.parquet')
    sp = sp[sp.adduct.isin(OBS.A7)]
    e180 = sp[sp.ingest_lib == 'enveda-180']
    obs = OBS.build(e180[keep_flag(e180)], 'inchikey14')[FL]
    obs_np = OBS.build(sp[sp.ingest_lib == 'enveda-np-examples'], 'inchikey14')[FL]
    df = pq.read_table(ROOT / 'data/train.parquet', columns=['ingest_lib', 'inchikey14', 'adduct']).to_pandas()
    g = df[df.ingest_lib == 'pluskal_ms2']
    ct = pd.crosstab(g.inchikey14, g.adduct)
    plk = pd.DataFrame({f: (ct[a] > 0).astype(np.float32) if a in ct else 0.0 for f, a in AD.items()}, index=ct.index)
    mu, sd = U_ds[:nT][fit_ok].mean(0), U_ds[:nT][fit_ok].std(0) + 1e-6
    Xb = np.concatenate([np.clip((U_ds - mu) / sd, -6, 6), U_fp.astype(np.float32)], 1).astype(np.float32)
    X = torch.tensor(Xb, device=DEV)

    def train(sets):
        rows, ys, lib = [], [], []
        for lab, code in sets:
            r = idx[lab.index].values
            ok = fit_ok[r]
            rows.append(r[ok])
            ys.append(lab.values[ok])
            lib.append(np.full(ok.sum(), code))
        rows, ys, lib = np.concatenate(rows), np.concatenate(ys).astype(np.float32), np.concatenate(lib)
        net = torch.nn.Sequential(torch.nn.Linear(Xb.shape[1] + 2, 1024), torch.nn.SiLU(), torch.nn.Dropout(0.3),
                                  torch.nn.Linear(1024, 512), torch.nn.SiLU(), torch.nn.Dropout(0.3),
                                  torch.nn.Linear(512, len(FL))).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
        rt, yt = torch.tensor(rows, device=DEV), torch.tensor(ys, device=DEV)
        lt = torch.nn.functional.one_hot(torch.tensor(lib, device=DEV), 2).float()
        for _ in range(12):
            net.train()
            perm = torch.randperm(len(rt), device=DEV)
            for i in range(0, len(perm), 1024):
                b = perm[i:i + 1024]
                opt.zero_grad()
                torch.nn.functional.binary_cross_entropy_with_logits(net(torch.cat([X[rt[b]], lt[b]], 1)), yt[b]).backward()
                opt.step()
        net.eval()
        e = torch.tensor([[1.0, 0.0]], device=DEV)
        with torch.no_grad():
            P = torch.cat([net(torch.cat([X[i:i + 16384], e.expand(min(16384, len(X) - i), 2)], 1)).cpu()
                           for i in range(0, len(X), 16384)]).numpy()
        return np.clip(1 / (1 + np.exp(-np.clip(P, -30, 30))), 1e-4, 1 - 1e-4)

    models = {'PAT_E180_PLK': train([(obs, 0), (plk, 1)]), 'PAT_PLK': train([(plk, 0)]), 'PAT_E180': train([(obs, 0)])}
    # ---- public FPNet cached candidates of the natural-product panel
    ids = pd.read_parquet(EXT / 'panel_metric_identities.parquet')
    sc = pd.read_parquet(EXT / 'panel_fpnet_scores.parquet')
    d = ids.merge(sc, on=['molecule', 'candidate_row', 'tier_row'], how='left')
    print('visited rows', len(d), 'in pool', int(d.in_original_pool.sum()), 'molecules', d.molecule.nunique())
    d = d[d.scorer_key.isin(uidx.index)].copy()
    d['u'] = uidx[d.scorer_key.values].values
    out = {}
    for base in ('fold0_full', 'ab_full'):
        e = d.dropna(subset=[base]).groupby(['molecule', 'scorer_key', 'u'], as_index=False)[base].max()
        e['is_true'] = e.scorer_key == e.molecule
        ok = e.groupby('molecule').agg(t=('is_true', 'sum'), n=('u', 'size'))
        keep = ok.index[(ok.t == 1) & (ok.n >= 2)]
        e = e[e.molecule.isin(keep)]
        mols = np.sort(e.molecule.unique())
        print(base, 'molecules with truth among identified pool candidates:', len(mols), 'of 250; mean candidates',
              round(len(e) / len(mols), 1))
        y = obs_np.reindex(e.molecule.values).fillna(0.0).values.astype(np.float32)
        gq = e.groupby('molecule')
        zf = gq[base].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9)).values
        res = {}
        for name, P in models.items():
            p = P[e.u.values]
            ll = (np.log(p) * y + np.log(1 - p) * (1 - y)).sum(1)
            zp = pd.Series(ll).groupby(e.molecule.values).transform(lambda s: (s - s.mean()) / (s.std() + 1e-9)).values
            rr = {}
            for lam in LAMS:
                s = zf + lam * zp
                t = pd.Series(np.where(e.is_true.values, s, np.nan)).groupby(e.molecule.values).transform('max').values
                rank = pd.Series((s > t + 1e-12).astype(float)).groupby(e.molecule.values).sum() + 1
                rr[lam] = np.where(rank.values <= 25, 1.0 / rank.values, 0.0)
            rng = np.random.default_rng(0)
            rec = {'n': int(len(mols))}
            for lam in LAMS:
                dlt = rr[lam] - rr[0.0]
                boot = [dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(2000)]
                rec[str(lam)] = {'mrr': float(rr[lam].mean()), 'top1': float((rr[lam] == 1).mean()), 'd': float(dlt.mean()),
                                 'ci': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                 'up_down': [int((dlt > 1e-9).sum()), int((dlt < -1e-9).sum())]}
            # cross-fitted lambda: choose on 4 folds, apply to the 5th (20 repetitions)
            cv = []
            for rep in range(20):
                perm = np.random.default_rng(100 + rep).permutation(len(mols))
                dl = np.zeros(len(mols))
                for f in range(5):
                    te = perm[f::5]
                    trn = np.setdiff1d(perm, te)
                    best = max(LAMS, key=lambda L: rr[L][trn].mean())
                    dl[te] = rr[best][te] - rr[0.0][te]
                cv.append(dl)
            cvm = np.mean(cv, axis=0)
            boot = [cvm[rng.integers(0, len(cvm), len(cvm))].mean() for _ in range(2000)]
            rec['crossfit'] = {'d': float(cvm.mean()), 'ci': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
            res[name] = rec
            print(base, name, ' '.join(f"L{lam}:{rec[str(lam)]['mrr']:.4f}({rec[str(lam)]['d']:+.4f})" for lam in LAMS))
            print('     top1', ' '.join(f"{rec[str(lam)]['top1']:.3f}" for lam in LAMS), '| L0.2 CI', [round(v, 4) for v in rec['0.2']['ci']],
                  'up/down', rec['0.2']['up_down'], '| crossfit', round(rec['crossfit']['d'], 4), [round(v, 4) for v in rec['crossfit']['ci']])
        out[base] = res
    (R / 's10_fpnet_panel.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
