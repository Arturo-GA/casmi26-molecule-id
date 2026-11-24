"""Independent checks of ART (frag2 partner losses), ExtLib reach/decoys and the subsample (scratch only)."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog('rdApp.*')
ROOT = Path(r'C:\Kaggle\CASMI 2026')
OUT = Path(__file__).parent
RUN = ROOT / 'experiments/a2_diez_aductos_20261124/runs/20261124T221306Z_oculto_np'
E_HID = 0.00054858
C29 = {'[M+H]+': -1.007276, '[M+NH4]+': -18.033823, '[M-H2O+H]+': -1.007276 + 18.010565, '[M-2H2O+H]+': -1.007276 + 36.02113,
       '[M+Na]+': -22.989218, '[M+K]+': -38.963158, '[M-H]-': 1.007276, '[M-H2O-H]-': 1.007276 + 18.010565,
       '[M+CH2O2-H]-': -44.998201, '[M+Cl]-': -34.969402}

cols = ['inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
df = pq.read_table(ROOT / 'data/train.parquet', columns=cols + ['ingest_lib'],
                   filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().reset_index(drop=True)
df['pos'] = df.ionization_mode == 'positive'
df['prec'] = df.precursor_mz.astype(float) - np.where(df.pos, E_HID, 0.0)          # hidden convention
mass = {s: Descriptors.ExactMolWt(Chem.MolFromSmiles(s)) for s in df.normalized_smiles.unique()}
df['M'] = df.normalized_smiles.map(mass)
# standard InChIKey14 of the truth vs the inchikey14 column
ik = {s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in df.normalized_smiles.unique()}
df['ik_std'] = df.normalized_smiles.map(ik)
print('inchikey14 column != standard InChIKey14 of normalized_smiles:', int((df.drop_duplicates('inchikey14').ik_std !=
                                                                             df.drop_duplicates('inchikey14').inchikey14).sum()))

# ---------------------------------------------------------------- ART: frag2 peaks = first 16 spectra, clean_peaks, prep_query
def clean_peaks(mz, it, prec, floor=0.001, topk=512, over=2.0):
    ok = (mz <= prec + over) & (mz > 0)
    mx = it[(mz <= prec + over)].max() if (mz <= prec + over).any() else 0.0
    if mx <= 0:
        return mz[:0], it[:0]
    keep = ok & (it >= floor * mx)
    idx = np.flatnonzero(keep)
    if len(idx) > topk:
        idx = idx[np.argsort(it[idx], kind='quicksort')[len(idx) - topk:]]
    m, v = mz[idx], it[idx] / mx
    o = np.argsort(m)
    return m[o].astype(np.float32), v[o].astype(np.float32)


def prep_query(mz, it, floor=0.002, topk=128):
    mx = it.max() if len(it) else 0.0
    if mx <= 0:
        return mz[:0], it[:0]
    idx = np.flatnonzero(it >= floor * mx)
    if len(idx) > topk:
        idx = np.sort(idx[np.argsort(it[idx])[len(idx) - topk:]])
    return mz[idx].astype(np.float64), it[idx].astype(np.float64)


LOSS = {'[M+NH4]+': 17.026549, '[M+CH2O2-H]-': 46.005479}
pats = {'nh2': Chem.MolFromSmarts('[#7;H2,H3;!$([#7]-[#7,#8]);!$([#7]=*)]'), 'cooh': Chem.MolFromSmarts('[CX3](=O)[OX2H1,OX1-]')}
art = {}
for a, lm in LOSS.items():
    cap = 'nh2' if 'NH4' in a else 'cooh'
    raw_flag, f2_flag, has = {}, {}, {}
    for key, g in df.groupby('inchikey14', sort=False):
        g16 = g.iloc[:16]
        raw = f2 = False
        for idx, s in g.iterrows():
            if s.adduct != a:
                continue
            mz = np.asarray(s.ms2_mzs, float); it = np.asarray(s.ms2_normalized_intensities, float)
            tol = max(0.005, s.prec * 10e-6)
            raw |= bool(((np.abs((s.prec - mz) - lm) <= tol) & (it > 0)).any())
            if idx in g16.index:
                m1, i1 = clean_peaks(mz, it, s.prec)
                m2, i2 = prep_query(m1.astype(np.float64), i1.astype(np.float64))
                f2 |= bool((np.abs((s.prec - m2) - lm) <= tol).any())
        if (g.adduct == a).any():
            raw_flag[key] = raw; f2_flag[key] = f2
            has[key] = Chem.MolFromSmiles(g.normalized_smiles.iloc[0]).HasSubstructMatch(pats[cap])
    k = list(raw_flag)
    art[a] = dict(molecules=len(k), peak_raw=sum(raw_flag.values()), peak_frag2=sum(f2_flag.values()),
                  lacks_cap_raw=sum(raw_flag[x] and not has[x] for x in k), lacks_cap_frag2=sum(f2_flag[x] and not has[x] for x in k),
                  has_cap_raw=sum(raw_flag[x] and has[x] for x in k), has_cap_frag2=sum(f2_flag[x] and has[x] for x in k))
print('ART', json.dumps(art))

# ---------------------------------------------------------------- ExtLib
ext = pd.read_parquet(ROOT / 'research/external/extlib_gnps_full/ext_meta.parquet')
print('ext_meta columns', ext.columns.tolist(), 'rows', len(ext))
nist = ext.source_library.astype(str).str.contains('NIST', case=False)
print('NIST rows', int(nist.sum()), 'source_library NaN', int(ext.source_library.isna().sum()))
print('ionization_mode values', ext.ionization_mode.astype(str).value_counts().to_dict())
ext = ext[~nist].copy()
ext['mode'] = np.where(ext.ionization_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
mb = pd.read_parquet(ROOT / '.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet',
                     columns=['smiles', 'inchikey', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])
print('MassBank rows', len(mb), 'ion_mode values', mb.ion_mode.astype(str).value_counts().to_dict(),
      'is_casmi_subset', mb.is_casmi_subset.value_counts(dropna=False).to_dict())
mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()].copy()
npk = np.array([int(((np.asarray(a, float) > 0) & (np.asarray(b, float) > 0)).sum()) for a, b in zip(mb.mzs, mb.intensities)])
mb = mb[npk >= 3].drop(columns=['mzs', 'intensities'])
print('MassBank after filters', len(mb), 'exact_mass NaN', int(mb.exact_mass.isna().sum()))
mb['mode'] = np.where(mb.ion_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
mb['prec'] = mb.exact_mass.astype(float) + 1.007276 * mb['mode']
mb['k14'] = mb.inchikey.astype(str).str[:14]
# also the metric key of MassBank smiles? (keys compared by inchikey only here)

refs = {'A': ext[['precursor_mz', 'inchikey14', 'normalized_smiles', 'mode']].rename(columns={'precursor_mz': 'p', 'inchikey14': 'k', 'normalized_smiles': 's'}),
        'B': mb[['prec', 'k14', 'smiles', 'mode']].rename(columns={'prec': 'p', 'k14': 'k', 'smiles': 's'})}
arr = {}
for src, r in refs.items():
    for mode in (1, -1):
        x = r[r['mode'] == mode].sort_values('p', kind='stable')
        arr[(src, mode)] = (x.p.to_numpy(float), x.k.astype(str).to_numpy(), x.s.to_numpy())
emcache = {}
def em(s):
    if s not in emcache:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        emcache[s] = Descriptors.ExactMolWt(m) if m is not None else None
    return emcache[s]

keysA = ext.groupby('inchikey14')['mode'].agg(set).to_dict()
keysB = mb.groupby('k14')['mode'].agg(set).to_dict()
rows = []
for key, g in df.groupby('inchikey14', sort=False):
    Mv = float(np.median(g.prec + g.adduct.map(C29)))
    r = dict(key=key, reachA=False, reachB=False, decA=False, decB=False, dec_nonH=False, dec_H=False,
             reach_viaH=False, reach_via_nonH=False)
    for _, s in g.iterrows():
        mode = 1 if s.pos else -1
        tol = s.prec * 10e-6 + 0.002
        nonH = s.adduct not in ('[M+H]+', '[M-H]-')
        for src in ('A', 'B'):
            P, K, S = arr[(src, mode)]
            lo, hi = np.searchsorted(P, s.prec - tol, 'left'), np.searchsorted(P, s.prec + tol, 'right')
            if hi <= lo:
                continue
            hit = bool((K[lo:hi] == key).any())
            dec = False
            for sm in S[lo:hi]:
                e = em(sm)
                if e is not None and abs(e - Mv) > max(0.003, 1e-5 * Mv):
                    dec = True; break
            r['reach' + src] |= hit
            r['dec' + src] |= dec
            if nonH:
                r['dec_nonH'] |= dec; r['reach_via_nonH'] |= hit
            else:
                r['dec_H'] |= dec; r['reach_viaH'] |= hit
    modes = set(np.where(g.pos, 1, -1))
    r['inA'] = key in keysA; r['inB'] = key in keysB
    r['inA_same_mode'] = bool(keysA.get(key, set()) & modes)
    r['inB_same_mode'] = bool(keysB.get(key, set()) & modes)
    r['has_H_in_B_mode'] = any(((a == '[M+H]+' and 1 in keysB.get(key, set())) or (a == '[M-H]-' and -1 in keysB.get(key, set())))
                               for a in g.adduct)
    rows.append(r)
X = pd.DataFrame(rows)
X['reach'] = X.reachA | X.reachB
X['inlib'] = X.inA | X.inB
X['unreach'] = X.inlib & ~X.reach
summ = dict(inA=int(X.inA.sum()), inA_same_mode=int(X.inA_same_mode.sum()), reachA=int(X.reachA.sum()), inB=int(X.inB.sum()),
            reachB=int(X.reachB.sum()), reachAB=int(X.reach.sum()), in_lib_unreachable=int(X.unreach.sum()),
            decA=int(X.decA.sum()), decB=int(X.decB.sum()), dec_nonH=int(X.dec_nonH.sum()),
            dec_nonH_and_reachable=int((X.dec_nonH & X.reach).sum()), dec_any_and_reachable=int(((X.decA | X.decB) & X.reach).sum()),
            unreach_no_same_mode_entry=int((X.unreach & ~X.inA_same_mode & ~X.inB_same_mode).sum()),
            unreach_B_same_mode_but_no_H_spectrum=int((X.unreach & X.inB_same_mode & ~X.has_H_in_B_mode).sum()),
            unreach_other=int((X.unreach & ((X.inA_same_mode) | (X.inB_same_mode & X.has_H_in_B_mode))).sum()))
print('EXT hidden', json.dumps(summ))
mc = pd.read_csv(RUN / 'molecules.csv')
h = mc[mc.conv == 'hidden'].set_index('inchikey14').loc[X.key]
for a, b in (('EXT_reachable', 'reachA'), ('EXTB_reachable', 'reachB'), ('EXT_decoyA_window', 'decA'), ('EXT_decoyB_window', 'decB'),
             ('EXT_decoy_nonH_window', 'dec_nonH')):
    print('mismatch', a, int((h[a].astype(bool).to_numpy() != X[b].to_numpy()).sum()))
X.to_csv(OUT / 'ext_hidden.csv', index=False)

# ---------------------------------------------------------------- subsample realised sizes
te = pd.read_parquet(ROOT / 'data/test.parquet', columns=['molecule_id'])
sizes = te.groupby('molecule_id').size().values
n = df.groupby('inchikey14', sort=False).size().values
exp_kept = np.mean([np.mean(np.minimum(sizes, k)) for k in n])
print('visible mean spectra/molecule', sizes.mean(), 'median', np.median(sizes), '| realised mean kept in subsample', round(exp_kept, 3))
rng = np.random.default_rng(0)
kept = [min(int(rng.choice(sizes)), k) for k in n for _ in range(1)]
print('one draw realised median kept', np.median(kept))
