"""E1/E2/E3: train the EPRIOR forward model (structure -> acquisition observables) with ep_model.py.

  bench : same split, thinned observables and original descriptors as COL-SIGNALS S3; writes the likelihood of
          every bench candidate pair (results/bench_ll.parquet) so that e2_parity.py can compare with p12.
  prod  : official normal form, every enveda-180 molecule except a scaffold-hash holdout (8 %) used for early
          stopping and residual scales; writes results/eprior.pt + .json (the file the notebook loads).

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/eprior_20261122/e1_train.py bench|prod
"""
import json
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'col_signals_20261120'))
import ep_model as EP  # noqa: E402
from s3_increment import hsplit, keep_flag  # noqa: E402

DEV = 'cuda'


def spectra_tab(sp):
    """spectra_table equivalent from the per-spectrum summaries of COL-SIGNALS S0 (same quantities)."""
    t = pd.DataFrame({'inchikey14': sp.inchikey14.values, 'a': sp.adduct.map(EP.A7).values,
                      'ce': [EP.ce_category(None, o) for o in sp.collision_energy_orig.values],
                      'tic': np.log10(sp.base_peak_intensity.values * sp.sum_int.values),
                      'bpi': np.log10(sp.base_peak_intensity.values),
                      'lsurv': np.log10(sp.prec_int.values / sp.sum_int.values + EP.EPS), 'ent': sp.entropy.values,
                      'depth': sp.wmz.values / sp.precursor_mz.values, 'nfr': np.log10(sp.n_ge1pct.values)})
    return t


def train(X, Y, fit_idx, val_idx, log):
    isbin = np.array([t in EP.BINARY for t in EP.TARGETS])
    Y = Y.copy()
    Y[:, isbin] = np.nan_to_num(Y[:, isbin], nan=0.0)
    ym = np.nanmean(Y[fit_idx], 0)
    ys = np.nanstd(Y[fit_idx], 0) + 1e-6
    ym[isbin], ys[isbin] = 0.0, 1.0
    Yz = (Y - ym) / ys
    Xg = torch.tensor(X, device=DEV)
    Yt = torch.tensor(np.nan_to_num(Yz, nan=0.0), device=DEV)
    Mt = torch.tensor(~np.isnan(Yz), device=DEV)
    bt = torch.tensor(isbin, device=DEV)
    net = EP.make_net(X.shape[1], len(EP.TARGETS)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    fi = torch.tensor(fit_idx, device=DEV)
    vi = torch.tensor(val_idx, device=DEV)

    def floss(idx):
        out = net(Xg[idx])
        y, m = Yt[idx], Mt[idx]
        lb = torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction='none')
        lr_ = torch.nn.functional.huber_loss(out, y, reduction='none', delta=2.0)
        l = torch.where(bt, lb, lr_) * m
        return (l.sum(0) / m.sum(0).clamp(min=1)).mean()

    best, state, bad = 1e9, None, 0
    for ep in range(60):
        net.train()
        perm = fi[torch.randperm(len(fi), device=DEV)]
        for i in range(0, len(perm), 1024):
            opt.zero_grad()
            floss(perm[i:i + 1024]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = floss(vi).item()
        if vl < best - 1e-4:
            best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        Pv = net(Xg[vi]).float().cpu().numpy()
    log('forward model epochs', ep + 1, 'val loss', round(best, 4))
    rs = np.ones(len(EP.TARGETS), np.float32)
    for j in range(len(EP.TARGETS)):
        m = ~np.isnan(Yz[val_idx, j])
        if not isbin[j] and m.sum() > 20:
            rs[j] = (Yz[val_idx[m], j] - Pv[m, j]).std()
    tix = {t: j for j, t in enumerate(EP.TARGETS)}
    fam_sd = {}
    for fam in ('ABS_MH', 'ABS_MmH'):
        cols = [tix[t] for t in EP.GROUPS[fam]]
        fam_sd[fam] = float(np.nanstd(np.nanmean(Yz[val_idx][:, cols] - Pv[:, cols], axis=1)))
    r2 = {}
    for j, t in enumerate(EP.TARGETS):
        m = ~np.isnan(Yz[val_idx, j])
        if not isbin[j] and m.sum() > 50:
            r2[t] = float(1 - ((Yz[val_idx[m], j] - Pv[m, j]) ** 2).mean() / Yz[val_idx[m], j].var())
    cfg = dict(targets=EP.TARGETS, ym=ym.tolist(), ys=ys.tolist(), rs=rs.tolist(), fam_sd=fam_sd, val_loss=best,
               val_r2=r2, epochs=ep + 1)
    return net, cfg, Yz


def main():
    mode = sys.argv[1]
    t0 = time.time()
    log = lambda *a: print(*a, f'[{time.time() - t0:.0f}s]', flush=True)  # noqa: E731
    torch.manual_seed(0)
    np.random.seed(0)
    sm = pd.read_parquet(SRC / 'struct_meta.parquet')
    nT = len(sm)
    idx_of = pd.Series(np.arange(nT), index=sm.inchikey14.values)
    skey = np.where(sm.scaffold.values == '', sm.inchikey14.values, sm.scaffold.values)
    h = np.array([hsplit(k) for k in skey])
    in_e, in_np = sm.in_enveda180.values, sm.in_np_examples.values
    sp = pd.read_parquet(SRC / 'enveda_spectra.parquet')
    sp = sp[sp.adduct.isin(EP.A7)].copy()
    sp['collision_energy_orig'] = sp.collision_energy_orig.str.replace(';', ',', regex=False)
    e180 = sp[sp.ingest_lib == 'enveda-180']
    kf = keep_flag(e180)
    obs_thin = EP.observables(spectra_tab(e180[kf]), 'inchikey14')
    obs_full = EP.observables(spectra_tab(e180), 'inchikey14')
    obs_np = EP.observables(spectra_tab(sp[sp.ingest_lib == 'enveda-np-examples']), 'inchikey14')
    log('observables: thinned', obs_thin.shape, 'full', obs_full.shape, 'np', obs_np.shape)
    isbin = np.array([t in EP.BINARY for t in EP.TARGETS])
    if mode == 'bench':
        pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key'])
        U_fp = np.concatenate([np.load(SRC / 'struct_fp.npy'), np.load(SRC / 'pool_fp.npy')])
        U_ds = np.concatenate([np.load(SRC / 'struct_desc.npy'), np.load(SRC / 'pool_desc.npy')])
        Y = np.full((nT, len(EP.TARGETS)), np.nan, np.float32)
        Y[idx_of[obs_thin.index].values] = obs_thin.values
        Y[idx_of[obs_np.index].values] = obs_np.values
        has = np.zeros(nT, bool)
        has[idx_of[obs_thin.index].values] = True
        has[idx_of[obs_np.index].values] = True
        fit_idx = np.where(in_e & (h >= 0.22) & ~in_np & has)[0]
        val_idx = np.where(in_e & (h >= 0.15) & (h < 0.22) & ~in_np & has)[0]
        d = np.clip(np.nan_to_num(U_ds, nan=0.0, posinf=0.0, neginf=0.0), -1e4, 1e4)
        cfg0 = dict(desc_mu=d[:nT][fit_idx].mean(0).tolist(), desc_sd=(d[:nT][fit_idx].std(0) + 1e-6).tolist())
        X = EP.design(U_ds, U_fp, cfg0)
        net, cfg, Yz = train(X[:nT], Y, fit_idx, val_idx, log)
        cfg.update(cfg0)
        P = EP.predict(net, X, DEV)
        Yb = Y.copy()
        Yb[:, isbin] = np.nan_to_num(Yb[:, isbin], nan=0.0)
        pairs = pd.read_parquet(SRC / 's3_pairs_s7.parquet', columns=['q', 'c'])
        qv, cv = pairs.q.values, pairs.c.values
        bounds = np.r_[0, np.flatnonzero(np.diff(qv)) + 1, len(qv)]
        cols = {g: np.zeros(len(pairs), np.float32) for g in EP.SCORE_GROUPS}
        for a, b in zip(bounds[:-1], bounds[1:]):
            ll = EP.loglik(Yb[qv[a]], P[cv[a:b]], cfg)
            for g in EP.SCORE_GROUPS:
                cols[g][a:b] = ll[g]
        pd.DataFrame(cols).to_parquet(OUT / 'bench_ll.parquet')
        (OUT / 'bench_forward.json').write_text(json.dumps(cfg, indent=1), encoding='utf-8')
        log('bench likelihoods written', len(pairs), '| fit', len(fit_idx), 'val', len(val_idx),
            '| val R2 (examples)', {k: round(v, 3) for k, v in list(cfg['val_r2'].items())[:6]})
        return
    # ------------------------------------------------------------------ production
    e_idx = np.where(in_e)[0]
    cache = OUT / 'e180_features_normal.npz'
    if cache.is_file():
        z = np.load(cache)
        fp, ds, ok = z['fp'], z['ds'], z['ok']
    else:
        with Pool(10) as pool:
            res = pool.map(partial(EP.smiles_features, normal=True), sm.normalized_smiles.values[e_idx].tolist(), chunksize=200)
        ok = np.array([r is not None for r in res])
        fp = np.stack([r[0] if r is not None else np.zeros(EP.N_FP // 8, np.uint8) for r in res])
        ds = np.stack([r[1] if r is not None else np.zeros(EP.N_DESC, np.float32) for r in res])
        np.savez_compressed(cache, fp=fp, ds=ds, ok=ok)
    log('normal-form features', fp.shape, ds.shape, 'parsed', float(ok.mean()))
    keys = sm.inchikey14.values[e_idx]
    Y = np.full((len(e_idx), len(EP.TARGETS)), np.nan, np.float32)
    pos = pd.Series(np.arange(len(e_idx)), index=keys)
    Y[pos[obs_full.index].values] = obs_full.values                    # continuous targets: every library spectrum
    thin = np.zeros((len(e_idx), int(isbin.sum())), np.float32)        # adduct flags: thinned like the test
    thin[pos[obs_thin.index].values] = obs_thin.values[:, isbin]
    Y[:, isbin] = thin
    has = np.zeros(len(e_idx), bool)
    has[pos[obs_full.index].values] = True
    hv = h[e_idx]
    fit_idx = np.where(ok & has & (hv >= 0.08))[0]
    val_idx = np.where(ok & has & (hv < 0.08))[0]
    d = np.clip(np.nan_to_num(ds, nan=0.0, posinf=0.0, neginf=0.0), -1e4, 1e4)
    cfg0 = dict(desc_mu=d[fit_idx].mean(0).tolist(), desc_sd=(d[fit_idx].std(0) + 1e-6).tolist())
    X = EP.design(ds, np.unpackbits(fp, axis=1), cfg0)
    n_models = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    nets, Pv, cfg = [], [], None
    for seed in range(n_models):                       # ensemble: same data, different seeds; predictions are averaged
        torch.manual_seed(seed)
        np.random.seed(seed)
        net, c, Yz = train(X, Y, fit_idx, val_idx, log)
        Pv.append(EP.predict(net, X[val_idx], DEV))
        nets.append(net.cpu())
        cfg = cfg or c
    P = np.mean(Pv, axis=0)
    isb = np.array([t in EP.BINARY for t in EP.TARGETS])
    rs = np.ones(len(EP.TARGETS), np.float32)          # residual scales of the AVERAGED prediction on the holdout
    r2 = {}
    for j, t in enumerate(EP.TARGETS):
        m = ~np.isnan(Yz[val_idx, j])
        if not isb[j] and m.sum() > 20:
            rs[j] = (Yz[val_idx[m], j] - P[m, j]).std()
            r2[t] = float(1 - ((Yz[val_idx[m], j] - P[m, j]) ** 2).mean() / Yz[val_idx[m], j].var())
    tix = {t: j for j, t in enumerate(EP.TARGETS)}
    fam_sd = {fam: float(np.nanstd(np.nanmean(Yz[val_idx][:, [tix[t] for t in EP.GROUPS[fam]]] - P[:, [tix[t] for t in EP.GROUPS[fam]]], axis=1)))
              for fam in ('ABS_MH', 'ABS_MmH')}
    members = ['eprior.pt'] + [f'eprior_{i}.pt' for i in range(1, n_models)]
    cfg.update(cfg0)
    cfg.update(rs=rs.tolist(), fam_sd=fam_sd, val_r2=r2, members=members, version='1.1', form='official normal form',
               train_molecules=int(len(fit_idx)), holdout_molecules=int(len(val_idx)),
               gamma=1.5, lam=dict(PATTERN=0.0, ENERGY=0.35, SHAPE=0.25, ABS=0.45, RATIO=0.17))
    for name, net in zip(members, nets):
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, OUT / name)
    (OUT / 'eprior.json').write_text(json.dumps(cfg, indent=1), encoding='utf-8')
    log('saved', members, '| fit', len(fit_idx), 'holdout', len(val_idx), '| median holdout R2 of the average',
        round(float(np.median(list(r2.values()))), 3))


if __name__ == '__main__':
    main()
