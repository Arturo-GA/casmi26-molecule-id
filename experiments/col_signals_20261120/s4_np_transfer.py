"""S4: does the forward model (structure -> acquisition observables) trained on enveda-180 transfer to the
250 natural-product examples (the library closest to the hidden test)?  Descriptive only.

Run with the GPU interpreter. Output: results/s4_np_transfer.json
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parent / 'results'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
BIN = ['has_MmH', 'has_FA', 'has_Na', 'has_NH4', 'has_K', 'has_Cl', 'has_MH']
REG = ['tic_MH_40', 'tic_MH_60', 'tic_MH_st', 'tic_MmH_40', 'lsurv_MH_20', 'lsurv_MH_st', 'lsurv_MH_40',
       'dtic_MH_40_60', 'd_posneg_40', 'ent_MH_40', 'ent_MH_60', 'depth_MH_40', 'depth_MH_60', 'nfr_MH_40']


def hsplit(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def main():
    torch.manual_seed(0)
    meta = pd.read_parquet(R / 'struct_meta.parquet')
    fp = np.load(R / 'struct_fp.npy')
    ds = np.clip(np.nan_to_num(np.load(R / 'struct_desc.npy'), nan=0.0, posinf=0.0, neginf=0.0), -1e4, 1e4)
    obs = pd.read_parquet(R / 'obs_e180.parquet')
    obn = pd.read_parquet(R / 'obs_np.parquet')
    targets = BIN + REG
    for o in (obs, obn):
        for c in targets:
            if c not in o:
                o[c] = np.nan
    idx = pd.Series(np.arange(len(meta)), index=meta.inchikey14.values)
    is_np = meta.in_np_examples.values
    key = np.where(meta.scaffold.values == '', meta.inchikey14.values, meta.scaffold.values)
    h = np.array([hsplit(k) for k in key])
    Y = np.full((len(meta), len(targets)), np.nan, np.float32)
    Y[idx[obs.index].values] = obs[targets].values
    Ynp = np.full((len(meta), len(targets)), np.nan, np.float32)
    Ynp[idx[obn.index].values] = obn[targets].values
    has = np.zeros(len(meta), bool)
    has[idx[obs.index].values] = True
    fit = has & ~is_np & (h >= 0.22)
    val = has & ~is_np & (h >= 0.15) & (h < 0.22)
    ev = has & ~is_np & (h < 0.15)
    isbin = np.array([t in BIN for t in targets])
    ym, ys = np.nanmean(Y[fit], 0), np.nanstd(Y[fit], 0) + 1e-6
    ym[isbin], ys[isbin] = 0, 1
    Yz = (Y - ym) / ys
    mu, sd = ds[fit].mean(0), ds[fit].std(0) + 1e-6
    X = torch.tensor(np.concatenate([np.clip((ds - mu) / sd, -6, 6), fp.astype(np.float32)], 1), device=DEV)
    Yt = torch.tensor(np.nan_to_num(Yz, nan=0.0), device=DEV)
    Mt = torch.tensor(~np.isnan(Yz), device=DEV)
    bt = torch.tensor(isbin, device=DEV)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 1024), torch.nn.SiLU(), torch.nn.Dropout(0.25),
                              torch.nn.Linear(1024, 512), torch.nn.SiLU(), torch.nn.Dropout(0.25),
                              torch.nn.Linear(512, len(targets))).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    fi = torch.tensor(np.where(fit)[0], device=DEV)
    vi = torch.tensor(np.where(val)[0], device=DEV)

    def loss_fn(ix):
        out = net(X[ix])
        y, m = Yt[ix], Mt[ix]
        l = torch.where(bt, torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction='none'),
                        torch.nn.functional.huber_loss(out, y, reduction='none', delta=2.0)) * m
        return (l.sum(0) / m.sum(0).clamp(min=1)).mean()

    best, state, bad = 1e9, None, 0
    for _ in range(60):
        net.train()
        perm = fi[torch.randperm(len(fi), device=DEV)]
        for i in range(0, len(perm), 1024):
            opt.zero_grad()
            loss_fn(perm[i:i + 1024]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = loss_fn(vi).item()
        if vl < best - 1e-4:
            best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        P = net(X).cpu().numpy()
    out = {}
    npi = np.where(is_np)[0]
    for j, t in enumerate(targets):
        rec = {}
        for name, rows, YY in (('e180_new_scaffolds', np.where(ev)[0], Y), ('np_examples', npi, Ynp)):
            y = YY[rows, j]
            if isbin[j]:
                y = np.nan_to_num(y, nan=0.0)
                if 0 < y.sum() < len(y):
                    rec[name] = {'n': int(len(y)), 'rate': float(y.mean()), 'auc': float(roc_auc_score(y, P[rows, j]))}
            else:
                m = ~np.isnan(y)
                if m.sum() >= 25:
                    yz = (y[m] - ym[j]) / ys[j]
                    p = P[rows[m], j]
                    rec[name] = {'n': int(m.sum()), 'r': float(np.corrcoef(yz, p)[0, 1]),
                                 'r2': float(1 - ((yz - p) ** 2).mean() / yz.var()), 'bias_sd_units': float((yz - p).mean())}
        out[t] = rec
        print(t, json.dumps(rec))
    (R / 's4_np_transfer.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
