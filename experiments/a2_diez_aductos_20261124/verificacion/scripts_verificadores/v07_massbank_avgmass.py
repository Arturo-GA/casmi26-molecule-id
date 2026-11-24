"""MassBank (Source B) exact_mass defect: share of rows whose exact_mass is not the monoisotopic mass of their SMILES, and
NP reachability / cosine when the synthetic precursor uses the RDKit monoisotopic mass instead (read-only, scratch only)."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*')
ROOT = 'C:/Kaggle/CASMI 2026'
E = 0.00054858
mb = pd.read_parquet(ROOT + '/.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet',
                     columns=['smiles', 'inchikey', 'exact_mass', 'precursor_mz', 'adduct', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])
mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna() & mb.exact_mass.notna()].copy()
npk = np.array([int(((np.asarray(a, float) > 0) & (np.asarray(b, float) > 0)).sum()) for a, b in zip(mb.mzs, mb.intensities)])
mb = mb[npk >= 3].copy()
mb['mode'] = np.where(mb.ion_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
mb['k14'] = mb.inchikey.astype(str).str[:14]
us = mb.smiles.unique()
em = {}
for s in us:
    mo = Chem.MolFromSmiles(s)
    em[s] = Descriptors.ExactMolWt(mo) if mo is not None else np.nan
mb['m_rd'] = mb.smiles.map(em)
dev = (mb.exact_mass - mb.m_rd).abs()
print('B rows used by the pipeline (non-casmi, >=3 peaks):', len(mb))
print(' |exact_mass - RDKit monoisotopic| > 0.01 Da:', int((dev > 0.01).sum()), f'({(dev > 0.01).mean():.4f})',
      '| > 0.05 Da:', int((dev > 0.05).sum()), '| RDKit parse failures:', int(mb.m_rd.isna().sum()))
print(' structures (k14) with at least one defective row:', mb[dev > 0.01].k14.nunique(), 'of', mb.k14.nunique(),
      '| structures with ALL rows defective:', int((mb.assign(bad=dev > 0.01).groupby('k14').bad.all()).sum()))
# is it the average molecular weight?
from rdkit.Chem import Descriptors as Dd
sub = mb[dev > 0.01].drop_duplicates('smiles').head(2000)
avg = sub.smiles.map(lambda s: Dd.MolWt(Chem.MolFromSmiles(s)))
print(' of defective rows (first 2000 unique smiles): |exact_mass - average MolWt| <= 0.02 Da:',
      int(((sub.exact_mass - avg).abs() <= 0.02).sum()), 'of', len(sub))

# NP queries (hidden convention) and reachability of the truth in B with the stored vs the RDKit mass
npx = pq.read_table(ROOT + '/data/train.parquet', columns=['ingest_lib', 'inchikey14', 'adduct', 'ionization_mode', 'precursor_mz',
                                                          'ms2_mzs', 'ms2_normalized_intensities'],
                    filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
npx['mode'] = np.where(npx.ionization_mode.eq('positive'), 1, -1)
npx['prec'] = npx.precursor_mz.astype(float) - np.where(npx['mode'] == 1, E, 0.0)
keys = set(npx.inchikey14)
mbk = mb[mb.k14.isin(keys)].copy()


def cosine(qm, qi, rm, ri, tol=0.015):
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa = qa / (np.linalg.norm(qa) + 1e-12); ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, 'left'); j1 = np.searchsorted(rm, qm + tol, 'right')
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); s += p; n += 1
    return float(s), n


res = []
for k, g in npx.groupby('inchikey14'):
    b = mbk[mbk.k14 == k]
    if b.empty:
        continue
    stored = fixed = False
    best_fixed = (0.0, 0)
    for _, s in g.iterrows():
        tol = s.prec * 10e-6 + 0.002
        bm = b[b['mode'] == s['mode']]
        if bm.empty:
            continue
        p_st = bm.exact_mass.to_numpy(float) + 1.007276 * s['mode']
        p_fx = bm.m_rd.to_numpy(float) + 1.007276 * s['mode']
        in_st = np.abs(p_st - s.prec) <= tol
        in_fx = np.abs(p_fx - s.prec) <= tol
        stored |= bool(in_st.any()); fixed |= bool(in_fx.any())
        if in_fx.any() and not in_st.any():
            qm = np.asarray(s.ms2_mzs, float); qi = np.asarray(s.ms2_normalized_intensities, float)
            ok = (qm > 0) & (qi > 0) & (qm <= s.prec + 0.5); qm, qi = qm[ok], qi[ok]; o = np.argsort(qm); qm, qi = qm[o], qi[o]
            for _, r in bm[in_fx].iterrows():
                rm = np.asarray(r.mzs, float); ri = np.asarray(r.intensities, float)
                okr = (rm > 0) & (ri > 0); rm, ri = rm[okr], ri[okr]; o = np.argsort(rm)
                c, n = cosine(qm, qi, rm[o], ri[o])
                if n >= 4 and c > best_fixed[0]:
                    best_fixed = (c, n)
    res.append(dict(k=k, reach_stored=stored, reach_fixed=fixed, best_cos_new=best_fixed[0], npk_new=best_fixed[1]))
r = pd.DataFrame(res)
print('\nNP structures in B (after filters):', len(r))
print(' reachable with stored exact_mass:', int(r.reach_stored.sum()), '| with RDKit monoisotopic mass:', int(r.reach_fixed.sum()),
      '| newly reachable:', int((r.reach_fixed & ~r.reach_stored).sum()))
nr = r[r.reach_fixed & ~r.reach_stored]
print(' newly reachable: best cosine >= 0.80 (>=4 peaks):', int((nr.best_cos_new >= 0.80).sum()), '| >= 0.72:', int((nr.best_cos_new >= 0.72).sum()))
print(nr.sort_values('best_cos_new', ascending=False).to_string())
