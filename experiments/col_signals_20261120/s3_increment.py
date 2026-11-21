"""S3: increment of the under-used column signals over an honest spectral scorer.

Everything is trained on fit scaffolds only. Evaluation molecules are scaffold-disjoint, their spectra are
thinned like the visible test (p_keep per spectrum), and candidates are all structures of the union
(train structures + V589 candidate pool) within +-10 ppm of the neutral mass.

Run with the GPU interpreter:  .cache/casmi-gpu/Scripts/python.exe -I -B s3_increment.py [--epochs N] [--smoke]
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
R = HERE / 'results'
sys.path.insert(0, str(HERE))
import s1_observables as OBS  # noqa: E402

DEV = 'cuda'
P_KEEP = 0.68
PPM = 10.0
MONO = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.972071, 'P': 30.97376163,
        'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473, 'Si': 27.9769265325,
        'B': 11.0093054, 'Se': 79.9165213, 'Na': 22.9897692809, 'K': 38.96370668, 'As': 74.9215965}
M1 = {'C': 0.010816, 'H': 0.000115, 'N': 0.003653, 'O': 0.000381, 'S': 0.007895, 'Si': 0.05080, 'B': 0.2484}
M2 = {'O': 0.002055, 'S': 0.04475, 'Cl': 0.3200, 'Br': 0.9728, 'Si': 0.03347}
FRE = re.compile(r'([A-Z][a-z]?)(\d*)')


def parse_formula(f):
    d = {}
    for el, n in FRE.findall(f.split('+')[0].split('-')[0]):
        d[el] = d.get(el, 0) + (int(n) if n else 1)
    return d


def hsplit(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def keep_flag(df):
    k = (df.inchikey14.astype(str) + '|' + df.adduct.astype(str) + '|' + df.collision_energy_orig.astype(str) + '|'
         + df.base_peak_intensity.round(0).astype(np.int64).astype(str) + '|' + df['n_peaks'].astype(str))
    return np.array([hsplit('thin' + x) < P_KEEP for x in k])


GROUPS = {
    'PATTERN': ['has_MmH', 'has_FA', 'has_Na', 'has_NH4', 'has_K', 'has_Cl', 'has_MH'],
    'ABS_MH': ['tic_MH_20', 'tic_MH_40', 'tic_MH_60', 'tic_MH_st'],
    'ABS_MmH': ['tic_MmH_20', 'tic_MmH_40', 'tic_MmH_60', 'tic_MmH_st'],
    'RATIO': ['d_posneg_40', 'd_posneg_st', 'd_MH_Na_st', 'd_MH_Na_40', 'd_MH_FA_40', 'd_MmH_FA_40'],
    'ENERGY': ['lsurv_MH_20', 'lsurv_MH_st', 'lsurv_MH_40', 'dtic_MH_20_40', 'dtic_MH_40_60', 'dtic_MH_st_40',
               'lsurv_MmH_20', 'lsurv_MmH_st', 'lsurv_MmH_40', 'dtic_MmH_20_40', 'dtic_MmH_40_60'],
    'SHAPE': ['ent_MH_20', 'ent_MH_40', 'ent_MH_60', 'depth_MH_20', 'depth_MH_40', 'depth_MH_60', 'nfr_MH_40',
              'nfr_MH_60', 'ent_MmH_40', 'ent_MmH_60', 'depth_MmH_40', 'depth_MmH_60'],
}
BINARY = set(GROUPS['PATTERN'])
GFEATS = ['PATTERN', 'ABS', 'RATIO', 'ENERGY', 'SHAPE', 'ISO']
ZCLIP = 6.0   # clip standardised residuals so out-of-distribution candidates cannot dominate a likelihood term

# ---------------------------------------------------------------- spectral model
V_FF, V_FC, V_LF, V_LC = 44000, 5000, 30000, 5000
V = V_FF + V_FC + V_LF + V_LC
CE_CAT = {'20': 0, '40': 1, '60': 2, '20,40,60': 3, '-20': 0, '-40': 1, '-60': 2, '-60,-40,-20': 3, '20;40;60': 3}


class SpecNet(torch.nn.Module):
    def __init__(self, n_meta, n_ctx, abs_mode, h=1024, out=1024):
        super().__init__()
        self.abs_mode = abs_mode
        self.inp = torch.nn.Linear(V, h, bias=False)
        self.inp_abs = torch.nn.Linear(V_FF + V_FC, h, bias=False) if abs_mode != 'none' else None
        self.meta = torch.nn.Linear(n_meta, h)
        self.ctx = torch.nn.Sequential(torch.nn.Linear(n_ctx, 512), torch.nn.SiLU(), torch.nn.Linear(512, h)) if n_ctx else None
        self.body = torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Dropout(0.2), torch.nn.Linear(h, h), torch.nn.SiLU(),
                                        torch.nn.Dropout(0.2), torch.nn.Linear(h, out))

    def forward(self, mz, it, pmz, bpi, meta, ctx):
        b = mz.shape[0]
        valid = (mz > 0).float()
        w = torch.sqrt(it.float()) * valid
        ff = ((mz - 40.0) / 0.01).floor().clamp(0, V_FF - 1).long()
        fc = V_FF + (mz / 0.1).floor().clamp(0, V_FC - 1).long()
        loss = pmz[:, None] - mz
        lv = valid * (loss > 0.5).float()
        lf = V_FF + V_FC + (loss / 0.01).floor().clamp(0, V_LF - 1).long()
        lc = V_FF + V_FC + V_LF + (loss / 0.1).floor().clamp(0, V_LC - 1).long()
        x = torch.zeros(b, V, device=mz.device)
        x.scatter_add_(1, torch.cat([ff, fc, lf, lc], 1), torch.cat([w, w, w * lv, w * lv], 1))
        h = self.inp(x) + self.meta(meta)
        if self.inp_abs is not None:
            if self.abs_mode == 'count':      # absolute ion counts (needs base_peak_intensity)
                cnt = (torch.log10(it.float() * bpi[:, None] + 1.0) - 0.9).clamp(0, 8) / 3.0 * valid
            else:                             # 'lognorm': same log transform on normalised intensity, no BPI
                cnt = torch.log10(it.float() * 1e4 + 1.0) / 4.0 * valid
            xa = torch.zeros(b, V_FF + V_FC, device=mz.device)
            xa.scatter_add_(1, torch.cat([ff, fc], 1), torch.cat([cnt, cnt], 1))
            h = h + self.inp_abs(xa)
        if self.ctx is not None:
            h = h + self.ctx(ctx)
        return self.body(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='v2')
    ap.add_argument('--arms', default='A0:none:0:0,A1:count:1:0,A1a:none:1:0,A1b:lognorm:0:0,A1c:count:0:0,A2:count:1:1,A2b:none:0:1')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()
    log = lambda *a: print(*a, f'[{time.time() - t0:.0f}s]', flush=True)  # noqa: E731

    # ------------------------------------------------------------ structures (union)
    sm = pd.read_parquet(R / 'struct_meta.parquet')
    pm = pd.read_parquet(R / 'pool_meta.parquet')
    U = pd.DataFrame({'key': np.concatenate([sm.inchikey14.values, pm.key.values]),
                      'formula': np.concatenate([sm.molecular_formula.values, pm.formula.values]),
                      'scaffold': np.concatenate([sm.scaffold.values, pm.scaffold.values])})
    U_fp = np.concatenate([np.load(R / 'struct_fp.npy'), np.load(R / 'pool_fp.npy')])
    U_ds = np.concatenate([np.load(R / 'struct_desc.npy'), np.load(R / 'pool_desc.npy')])
    U_ds = np.clip(np.nan_to_num(U_ds, nan=0.0, posinf=0.0, neginf=0.0), -1e4, 1e4)
    nT = len(sm)
    fcache = {}
    mass = np.zeros(len(U))
    t1 = np.zeros(len(U), dtype=np.float32)
    t2 = np.zeros(len(U), dtype=np.float32)
    for i, f in enumerate(U.formula.values):
        if f not in fcache:
            d = parse_formula(f)
            m = sum(MONO.get(e, np.nan) * n for e, n in d.items())
            a1 = sum(M1.get(e, 0.0) * n for e, n in d.items())
            a2 = sum(M2.get(e, 0.0) * n for e, n in d.items()) + 0.5 * (M1['C'] * d.get('C', 0)) ** 2
            fcache[f] = (m, a1, a2)
        mass[i], t1[i], t2[i] = fcache[f]
    okm = ~np.isnan(mass)
    log('union', len(U), 'train structs', nT, 'mass ok', okm.mean())
    skey = np.where(U.scaffold.values == '', U.key.values, U.scaffold.values)
    h = np.array([hsplit(k) for k in skey[:nT]])
    in_e = sm.in_enveda180.values
    in_np = sm.in_np_examples.values
    is_eval = in_e & (h < 0.15) & ~in_np
    is_val = in_e & (h >= 0.15) & (h < 0.22) & ~in_np
    is_fit = in_e & (h >= 0.22) & ~in_np
    idx_of = pd.Series(np.arange(nT), index=sm.inchikey14.values)
    log('fit', is_fit.sum(), 'val', is_val.sum(), 'eval', is_eval.sum(), 'np', in_np.sum())

    # ------------------------------------------------------------ thinned observables
    sp = pd.read_parquet(R / 'enveda_spectra.parquet')
    sp = sp[sp.adduct.isin(OBS.A7)]
    sp['collision_energy_orig'] = sp.collision_energy_orig.str.replace(';', ',', regex=False)
    e180 = sp[sp.ingest_lib == 'enveda-180']
    kf = keep_flag(e180)
    obs = OBS.build(e180[kf], 'inchikey14')
    obs_np = OBS.build(sp[sp.ingest_lib == 'enveda-np-examples'], 'inchikey14')
    log('thinned obs', obs.shape, 'kept spectra', kf.mean(), 'mols with obs', len(obs), 'np obs', obs_np.shape)
    targets = [t for g in GROUPS.values() for t in g]
    extra = ['m1r_MH', 'm2r_MH']
    for o in (obs, obs_np):
        for c in targets + extra:
            if c not in o:
                o[c] = np.nan
    Y = np.full((nT, len(targets)), np.nan, dtype=np.float32)
    ISOY = np.full((nT, 2), np.nan, dtype=np.float32)
    ii = idx_of[obs.index].values
    Y[ii] = obs[targets].values
    ISOY[ii] = obs[extra].values
    npi = idx_of[obs_np.index].values
    Y[npi] = obs_np[targets].values      # np-examples use their own (un-thinned) spectra
    ISOY[npi] = obs_np[extra].values
    has_obs = np.zeros(nT, dtype=bool)
    has_obs[ii] = True
    has_obs[npi] = True
    isbin = np.array([t in BINARY for t in targets])
    Yb = Y.copy()
    Yb[:, isbin] = np.nan_to_num(Yb[:, isbin], nan=0.0)   # absent adduct = 0
    Y = Yb
    fitm = is_fit & has_obs
    valm = is_val & has_obs
    ym = np.nanmean(Y[fitm], 0)
    ys = np.nanstd(Y[fitm], 0) + 1e-6
    ym[isbin], ys[isbin] = 0.0, 1.0
    Yz = (Y - ym) / ys

    # ------------------------------------------------------------ forward model: structure -> observables
    mu, sd = U_ds[:nT][fitm].mean(0), U_ds[:nT][fitm].std(0) + 1e-6
    X = torch.tensor(np.concatenate([np.clip((U_ds - mu) / sd, -6, 6), U_fp.astype(np.float32)], 1), dtype=torch.float32)
    Yt = torch.tensor(np.nan_to_num(Yz, nan=0.0), device=DEV)
    Mt = torch.tensor(~np.isnan(Yz), device=DEV)
    bt = torch.tensor(isbin, device=DEV)
    fwd = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 1024), torch.nn.SiLU(), torch.nn.Dropout(0.25),
                              torch.nn.Linear(1024, 512), torch.nn.SiLU(), torch.nn.Dropout(0.25),
                              torch.nn.Linear(512, len(targets))).to(DEV)
    opt = torch.optim.AdamW(fwd.parameters(), lr=1e-3, weight_decay=1e-4)
    Xg = X[:nT].to(DEV)
    fi = torch.tensor(np.where(fitm)[0], device=DEV)
    vi = torch.tensor(np.where(valm)[0], device=DEV)

    def floss(idx):
        out = fwd(Xg[idx])
        y, m = Yt[idx], Mt[idx]
        lb = torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction='none')
        lr_ = torch.nn.functional.huber_loss(out, y, reduction='none', delta=2.0)
        l = torch.where(bt, lb, lr_) * m
        return (l.sum(0) / m.sum(0).clamp(min=1)).mean()

    best, state, bad = 1e9, None, 0
    for ep in range(3 if args.smoke else 60):
        fwd.train()
        perm = fi[torch.randperm(len(fi), device=DEV)]
        for i in range(0, len(perm), 1024):
            opt.zero_grad()
            floss(perm[i:i + 1024]).backward()
            opt.step()
        fwd.eval()
        with torch.no_grad():
            vl = floss(vi).item()
        if vl < best - 1e-4:
            best, bad, state = vl, 0, {k: v.clone() for k, v in fwd.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    fwd.load_state_dict(state)
    fwd.eval()
    with torch.no_grad():
        P = torch.cat([fwd(X[i:i + 16384].to(DEV)).float().cpu() for i in range(0, len(X), 16384)]).numpy()
    del Xg
    log('forward model epochs', ep + 1, 'val', round(best, 4))
    tix = {t: j for j, t in enumerate(targets)}
    vsel = np.where(valm)[0]
    rs = np.ones(len(targets), dtype=np.float32)
    for j in range(len(targets)):
        m = ~np.isnan(Yz[vsel, j])
        if not isbin[j] and m.sum() > 20:
            rs[j] = (Yz[vsel[m], j] - P[vsel[m], j]).std()
    fam_sd = {}
    for fam in ('ABS_MH', 'ABS_MmH'):
        cols = [tix[t] for t in GROUPS[fam]]
        r = np.nanmean(Yz[vsel][:, cols] - P[vsel][:, cols], axis=1)
        fam_sd[fam] = float(np.nanstd(r))
    # isotope calibration on fit molecules (measured vs theoretical)
    iso_cal = []
    for k, th in enumerate((t1, t2)):
        m = fitm & ~np.isnan(ISOY[:, k])
        A = np.stack([np.ones(m.sum()), th[:nT][m]], 1)
        coef, *_ = np.linalg.lstsq(A, ISOY[m, k], rcond=None)
        res = ISOY[m, k] - A @ coef
        iso_cal.append((float(coef[0]), float(coef[1]), float(res.std()), float(np.corrcoef(th[:nT][m], ISOY[m, k])[0, 1])))
    log('fam_sd', fam_sd, 'iso_cal (a,b,sd,r)', iso_cal)

    # ------------------------------------------------------------ spectra pack
    pk = pd.read_parquet(R / 'pack_meta.parquet')
    pk['collision_energy_orig'] = pk.collision_energy_orig.str.replace(';', ',', regex=False)
    pk = pk.rename(columns={'num_peaks': 'n_peaks'})
    mzs = np.load(R / 'pack_mz.npy', mmap_mode='r')
    its = np.load(R / 'pack_it.npy', mmap_mode='r')
    mol = idx_of.reindex(pk.inchikey14.values).values
    assert not np.isnan(mol).any()
    mol = mol.astype(np.int64)
    is180 = (pk.ingest_lib == 'enveda-180').values
    kp = np.ones(len(pk), dtype=bool)
    kp[is180] = keep_flag(pk[is180])
    tr_rows = np.where(is180 & is_fit[mol])[0]
    va_rows = np.where(is180 & is_val[mol] & kp)[0]
    ev_rows = np.where((is180 & is_eval[mol] & kp) | (~is180))[0]
    if args.smoke:
        tr_rows = tr_rows[:60000]
    log('spectra fit', len(tr_rows), 'val', len(va_rows), 'eval+np', len(ev_rows))
    A7 = list(OBS.A7)
    ad = pk.adduct.map({a: i for i, a in enumerate(A7)}).values
    ce = pk.collision_energy_orig.map(CE_CAT).fillna(4).astype(int).values
    metaA = np.zeros((len(pk), 7 + 5 + 1), dtype=np.float32)
    metaA[np.arange(len(pk)), ad] = 1
    metaA[np.arange(len(pk)), 7 + ce] = 1
    metaA[:, 12] = pk.precursor_mz.values / 500.0
    lb = np.log10(pk.base_peak_intensity.values)
    metaB = np.concatenate([metaA, np.stack([(lb - 5) / 2, (np.log10(pk.base_peak_intensity.values * pk.sum_int.values) - 5.5) / 2,
                                             (np.log10(pk.n_peaks.values) - 2) / 1], 1).astype(np.float32)], 1)
    # molecule context = thinned observables (z-scored, NaN->0) + mask
    allc = [c for c in obs.columns if c not in ('n_spec', 'pmz_MH')]
    C = np.full((nT, len(allc)), np.nan, dtype=np.float32)
    C[ii] = obs[allc].values
    C[npi] = obs_np.reindex(columns=allc).values
    cm, cs = np.nanmean(C[fitm], 0), np.nanstd(C[fitm], 0) + 1e-6
    Cz = np.nan_to_num((C - cm) / cs, nan=0.0)
    ctx_all = np.concatenate([np.clip(Cz, -6, 6), (~np.isnan(C)).astype(np.float32)], 1).astype(np.float32)

    g_mz = torch.tensor(np.ascontiguousarray(mzs), device=DEV)
    g_it = torch.tensor(np.ascontiguousarray(its), device=DEV)
    g_pmz = torch.tensor(pk.precursor_mz.values.astype(np.float32), device=DEV)
    g_bpi = torch.tensor(pk.base_peak_intensity.values.astype(np.float32), device=DEV)
    g_mol = torch.tensor(mol, device=DEV)
    g_fp = torch.tensor(U_fp[:nT], device=DEV)
    g_ctx = torch.tensor(ctx_all, device=DEV)
    arms = {}
    for spec in args.arms.split(','):
        nm, amode, glob, cx = spec.split(':')
        arms['SPEC_' + nm] = (metaB if glob == '1' else metaA, amode, cx == '1')
    mol_logit = {}
    tr = torch.tensor(tr_rows, device=DEV)
    va = torch.tensor(va_rows, device=DEV)
    evr = torch.tensor(ev_rows, device=DEV)
    for arm, (metaX, use_abs, use_ctx) in arms.items():
        torch.manual_seed(args.seed)
        g_meta = torch.tensor(metaX, device=DEV)
        net = SpecNet(metaX.shape[1], ctx_all.shape[1] if use_ctx else 0, use_abs).to(DEV)
        best_val, best_logit = 1e9, None
        steps = args.epochs * (len(tr) // 1024 + 1)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)

        def run(rows, train):
            out = net(g_mz[rows], g_it[rows], g_pmz[rows], g_bpi[rows], g_meta[rows], g_ctx[g_mol[rows]] if use_ctx else None)
            if not train:
                return out
            return torch.nn.functional.binary_cross_entropy_with_logits(out, g_fp[g_mol[rows]].float())

        for ep in range(args.epochs):
            net.train()
            perm = tr[torch.randperm(len(tr), device=DEV)]
            tot = 0.0
            for i in range(0, len(perm), 1024):
                opt.zero_grad()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    l = run(perm[i:i + 1024], True)
                l.backward()
                opt.step()
                sched.step()
                tot += l.item()
            net.eval()
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                vl = np.mean([torch.nn.functional.binary_cross_entropy_with_logits(
                    run(va[i:i + 4096], False).float(), g_fp[g_mol[va[i:i + 4096]]].float()).item() for i in range(0, len(va), 4096)])
            log(arm, 'ep', ep + 1, 'train', round(tot / (len(perm) / 1024), 4), 'val', round(float(vl), 4))
            if vl < best_val:   # early stopping on validation BCE: keep that epoch's evaluation logits
                best_val = float(vl)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    z = torch.cat([run(evr[i:i + 4096], False).float() for i in range(0, len(evr), 4096)])
                agg = torch.zeros(nT, 1024, device=DEV).index_add_(0, g_mol[evr], z)
                cnt = torch.zeros(nT, device=DEV).index_add_(0, g_mol[evr], torch.ones(len(evr), device=DEV))
                best_logit = (agg / cnt.clamp(min=1)[:, None]).cpu().numpy()
                n_spec_eval = cnt.cpu().numpy()
        mol_logit[arm] = best_logit
        log(arm, 'best val', round(best_val, 4))
        del net, opt, g_meta
        torch.cuda.empty_cache()
    del g_mz, g_it
    torch.cuda.empty_cache()

    # ------------------------------------------------------------ candidate features
    order = np.argsort(mass)
    ms = mass[order]
    q_idx = np.where((is_eval | in_np) & (n_spec_eval > 0) & okm[:nT])[0]
    if args.smoke:
        q_idx = q_idx[:800]
    sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -30, 30)))  # noqa: E731
    arm_names = list(arms)
    FEATS = arm_names + GFEATS
    o = len(arm_names)
    Q, Cc, F, TRUE, SAMEF = [], [], [], [], []
    gcols = {g: [tix[t] for t in v] for g, v in GROUPS.items()}
    for q in q_idx:
        m = mass[q]
        lo, hi = np.searchsorted(ms, [m * (1 - PPM * 1e-6), m * (1 + PPM * 1e-6)])
        cand = order[lo:hi]
        if len(cand) < 2:
            continue
        f = np.zeros((len(cand), len(FEATS)), dtype=np.float32)
        fpc = U_fp[cand].astype(np.float32)
        for k, arm in enumerate(arm_names):
            f[:, k] = fpc @ mol_logit[arm][q]
        y, yz = Y[q], Yz[q]
        Pc = P[cand]
        pb = np.clip(sig(Pc[:, gcols['PATTERN']]), 1e-4, 1 - 1e-4)
        yb = y[gcols['PATTERN']]
        f[:, o] = (np.log(pb) * yb + np.log(1 - pb) * (1 - yb)).sum(1)
        for fam in ('ABS_MH', 'ABS_MmH'):
            cols = np.array(gcols[fam])
            mobs = ~np.isnan(yz[cols])
            if mobs.any():
                rbar = (yz[cols][mobs][None, :] - Pc[:, cols[mobs]]).mean(1)
                f[:, o + 1] += -0.5 * np.clip(rbar / fam_sd[fam], -ZCLIP, ZCLIP) ** 2
        for k, g in ((o + 2, 'RATIO'), (o + 3, 'ENERGY'), (o + 4, 'SHAPE')):
            cols = np.array(gcols[g])
            mobs = ~np.isnan(yz[cols])
            if mobs.any():
                zr = np.clip((yz[cols][mobs][None, :] - Pc[:, cols[mobs]]) / rs[cols[mobs]], -ZCLIP, ZCLIP)
                f[:, k] = (-0.5 * zr ** 2).sum(1)
        for k, th in enumerate((t1, t2)):
            if not np.isnan(ISOY[q, k]):
                a, b, s, _ = iso_cal[k]
                f[:, o + 5] += -0.5 * np.clip((ISOY[q, k] - (a + b * th[cand])) / s, -ZCLIP, ZCLIP) ** 2
        Q.append(np.full(len(cand), q))
        Cc.append(cand)
        F.append(f)
        TRUE.append(cand == q)
        SAMEF.append(U.formula.values[cand] == U.formula.values[q])
    Q, Cc, F = np.concatenate(Q), np.concatenate(Cc), np.concatenate(F)
    TRUE, SAMEF = np.concatenate(TRUE), np.concatenate(SAMEF)
    df = pd.DataFrame(F, columns=FEATS)
    df['q'], df['c'], df['is_true'], df['same_formula'] = Q, Cc, TRUE, SAMEF
    sfx = ('_smoke' if args.smoke else '') + '_' + args.tag
    df.to_parquet(R / f's3_pairs{sfx}.parquet')
    qi = pd.DataFrame({'q': q_idx})
    qi['scaffold'] = skey[q_idx]
    qi['is_np'] = in_np[q_idx]
    qi['n_spec'] = n_spec_eval[q_idx]
    qi['key'] = U.key.values[q_idx]
    # per-molecule median log10 BPI of the evaluation spectra, for stratified reading
    lbs = pd.Series(lb[ev_rows]).groupby(mol[ev_rows]).median()
    qi['lbpi'] = lbs.reindex(q_idx).values
    qi.to_parquet(R / f's3_queries{sfx}.parquet')
    json.dump({'fam_sd': fam_sd, 'iso_cal': iso_cal, 'targets': targets, 'p_keep': P_KEEP, 'ppm': PPM,
               'n_queries': int(df.q.nunique()), 'n_pairs': int(len(df))},
              open(R / f's3_build{sfx}.json', 'w'), indent=1)
    log('pairs', len(df), 'queries', df.q.nunique(), 'mean cands', len(df) / df.q.nunique())


if __name__ == '__main__':
    main()
