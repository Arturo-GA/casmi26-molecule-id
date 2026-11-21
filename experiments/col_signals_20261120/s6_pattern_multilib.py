"""S6: adduct-set likelihood with a forward model trained on enveda-180 + pluskal_ms2 (MSnLib), evaluated as an
increment over the honest spectral scorer on (a) new enveda-180 scaffolds (half B) and (b) the 250 natural-product
examples.  Uses the candidate pairs of s3 (tag v2).  GPU interpreter.  Output: results/s6_metrics.json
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
sys.path.insert(0, str(HERE))
import s1_observables as OBS  # noqa: E402
from s3_fuse import fit_weights, hsplit, ranks  # noqa: E402
from s3_increment import keep_flag  # noqa: E402

DEV = 'cuda'
FL = ['has_MmH', 'has_FA', 'has_Na', 'has_NH4', 'has_K', 'has_Cl', 'has_MH']
AD = {'has_MmH': '[M-H]-', 'has_FA': '[M+CH2O2-H]-', 'has_Na': '[M+Na]+', 'has_NH4': '[M+NH4]+', 'has_K': '[M+K]+',
      'has_Cl': '[M+Cl]-', 'has_MH': '[M+H]+'}


def main():
    torch.manual_seed(0)
    sm = pd.read_parquet(R / 'struct_meta.parquet')
    pm = pd.read_parquet(R / 'pool_meta.parquet')
    nT = len(sm)
    U_fp = np.concatenate([np.load(R / 'struct_fp.npy'), np.load(R / 'pool_fp.npy')])
    U_ds = np.concatenate([np.load(R / 'struct_desc.npy'), np.load(R / 'pool_desc.npy')])
    U_ds = np.clip(np.nan_to_num(U_ds, nan=0.0, posinf=0.0, neginf=0.0), -1e4, 1e4)
    skey = np.where(sm.scaffold.values == '', sm.inchikey14.values, sm.scaffold.values)
    h = np.array([hsplit(k) for k in skey])
    idx = pd.Series(np.arange(nT), index=sm.inchikey14.values)
    is_np = sm.in_np_examples.values
    fit_ok = (h >= 0.22) & ~is_np            # same fit scaffolds as s3; np-examples never used
    # observed flags
    sp = pd.read_parquet(R / 'enveda_spectra.parquet')
    sp = sp[sp.adduct.isin(OBS.A7)]
    e180 = sp[sp.ingest_lib == 'enveda-180']
    obs = OBS.build(e180[keep_flag(e180)], 'inchikey14')[FL]          # thinned like the test
    obs_np = OBS.build(sp[sp.ingest_lib == 'enveda-np-examples'], 'inchikey14')[FL]
    df = pq.read_table(ROOT / 'data/train.parquet', columns=['ingest_lib', 'inchikey14', 'adduct']).to_pandas()
    g = df[df.ingest_lib == 'pluskal_ms2']
    ct = pd.crosstab(g.inchikey14, g.adduct)
    plk = pd.DataFrame({f: (ct[a] > 0).astype(np.float32) if a in ct else 0.0 for f, a in AD.items()}, index=ct.index)
    mu, sd = U_ds[:nT][fit_ok].mean(0), U_ds[:nT][fit_ok].std(0) + 1e-6
    Xb = np.concatenate([np.clip((U_ds - mu) / sd, -6, 6), U_fp.astype(np.float32)], 1).astype(np.float32)

    def train(sets):
        """sets: list of (labels frame, library code). Library code is an input so base rates can differ by protocol."""
        rows, ys, lib = [], [], []
        for lab, code in sets:
            r = idx[lab.index].values
            ok = fit_ok[r]
            rows.append(r[ok])
            ys.append(lab.values[ok])
            lib.append(np.full(ok.sum(), code))
        rows, ys, lib = np.concatenate(rows), np.concatenate(ys).astype(np.float32), np.concatenate(lib)
        X = torch.tensor(Xb, device=DEV)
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
        e = torch.tensor([[1.0, 0.0]], device=DEV)       # predict under the Enveda protocol
        with torch.no_grad():
            P = torch.cat([net(torch.cat([X[i:i + 16384], e.expand(min(16384, len(X) - i), 2)], 1)).cpu()
                           for i in range(0, len(X), 16384)]).numpy()
        del X
        return np.clip(1 / (1 + np.exp(-np.clip(P, -30, 30))), 1e-4, 1 - 1e-4)

    models = {'PAT_E180': train([(obs, 0)]), 'PAT_E180_PLK': train([(obs, 0), (plk, 1)]), 'PAT_PLK': train([(plk, 0)])}
    TAG = sys.argv[1] if len(sys.argv) > 1 else 'v2'
    B0 = sys.argv[2] if len(sys.argv) > 2 else 'SPEC_A0'
    pairs = pd.read_parquet(R / f's3_pairs_{TAG}.parquet', columns=['q', 'c', 'is_true', 'same_formula', B0, 'SPEC_A1b', 'PATTERN', 'ENERGY', 'RATIO'])
    qi = pd.read_parquet(R / f's3_queries_{TAG}.parquet').set_index('q')
    qi['half'] = np.where(qi.is_np, 'NP', [('A' if hsplit('ab' + s) < 0.5 else 'B') for s in qi.scaffold])
    Yq = np.zeros((nT, len(FL)), np.float32)
    Yq[idx[obs.index].values] = obs.values
    Yq[idx[obs_np.index].values] = obs_np.values
    y = Yq[pairs.q.values]
    for name, P in models.items():
        p = P[pairs.c.values]
        pairs[name] = (np.log(p) * y + np.log(1 - p) * (1 - y)).sum(1)
    out = {}
    for regime in ('MASS', 'FORMULA'):
        d = pairs if regime == 'MASS' else pairs[pairs.same_formula]
        n_c = d.groupby('q').size()
        d = d[d.q.isin(n_c.index[n_c >= 2])]
        qs = np.sort(d.q.unique())
        code = pd.Series(np.arange(len(qs)), index=qs)
        qc = torch.as_tensor(code[d.q.values].values.copy(), device=DEV)
        tr = torch.as_tensor(d.is_true.values.copy(), device=DEV)
        info = qi.loc[qs]
        nq = len(qs)
        cols = [B0, 'SPEC_A1b', 'PATTERN', 'ENERGY', 'RATIO'] + list(models)
        Ft = torch.as_tensor(d[cols].values.astype(np.float32), device=DEV)
        cnt = torch.zeros(nq, device=DEV).index_add_(0, qc, torch.ones(len(qc), device=DEV))
        mean = torch.zeros(nq, Ft.shape[1], device=DEV).index_add_(0, qc, Ft) / cnt[:, None]
        Fs = Ft / (((Ft - mean[qc]) ** 2).mean(0).sqrt() + 1e-9)
        hA = torch.as_tensor(info.half.values == 'A', device=DEV)
        mA = hA[qc]
        qa = torch.nonzero(hA).squeeze(1)
        remap = torch.full((nq,), -1, device=DEV, dtype=torch.long)
        remap[qa] = torch.arange(len(qa), device=DEV)
        res = {}
        rr = {}
        combos = {B0: [B0], 'A0+PATTERN(s3)': [B0, 'PATTERN']}
        for m in models:
            combos[m + '_alone'] = [m]
            combos['A0+' + m] = [B0, m]
            combos['A0+' + m + '+EN+RA'] = [B0, m, 'ENERGY', 'RATIO']
            combos['A1b+' + m] = ['SPEC_A1b', m]
        combos['SPEC_A1b'] = ['SPEC_A1b']
        for name, feats in combos.items():
            j = [cols.index(f) for f in feats]
            w, _ = fit_weights(Fs[mA][:, j], remap[qc[mA]], tr[mA], len(qa))
            rk = ranks((Fs[:, j] * torch.as_tensor(w, device=DEV)).sum(1), qc, tr, nq)
            rr[name] = np.where(rk <= 25, 1.0 / rk, 0.0)
            res[name] = {'weights': dict(zip(feats, map(float, w)))}
        rng = np.random.default_rng(0)
        for name in combos:
            base = 'SPEC_A1b' if name.startswith('A1b+') else B0
            for half in ('B', 'NP'):
                m = (info.half.values == half)
                dd = pd.DataFrame({'s': info.scaffold.values[m], 'd': (rr[name] - rr[base])[m]})
                gg = dd.groupby('s').agg(d=('d', 'sum'), n=('d', 'size'))
                bs = [gg.d.values[ix].sum() / gg.n.values[ix].sum() for ix in (rng.integers(0, len(gg), len(gg)) for _ in range(500))]
                res[name][half] = {'n': int(m.sum()), 'mrr': float(rr[name][m].mean()), 'd_vs_base': float(dd.d.mean()),
                                   'ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                   'up_down': [int((dd.d > 1e-9).sum()), int((dd.d < -1e-9).sum())], 'base': base}
        out[regime] = res
        print(f'===== {regime}')
        for name in combos:
            b, n = res[name]['B'], res[name]['NP']
            print(f"{name:22s} B: {b['mrr']:.4f} {b['d_vs_base']:+.4f} [{b['ci'][0]:+.4f},{b['ci'][1]:+.4f}] {str(b['up_down']):>13s}"
                  f" | NP(n={n['n']}): {n['mrr']:.4f} {n['d_vs_base']:+.4f} [{n['ci'][0]:+.4f},{n['ci'][1]:+.4f}] {str(n['up_down']):>10s}")
    (R / f's6_metrics_{TAG}.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
