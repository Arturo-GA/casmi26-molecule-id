"""Read-only: adduct-implied structural constraints and spectrum informativeness (no project file written).
A) water-loss precursor adducts -> OH-group constraint: share of true structures with >=1 / >=2 OH, vs same-formula train structures
B) [M+Cl]- spectra: intensity share of Cl- (34.9694 / 36.9659) and of [M-H]- ; formate spectra: share at [M-H]-
C) np-examples: molecules carrying each rare adduct, and whether they also carry another adduct
D) precursor isotope peaks transmitted into MS2 (np-examples): M+1 / M+2 relative to the precursor peak
"""
import sys, json
import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
ROOT, OUT = sys.argv[1], sys.argv[2]
res = {}
meta = pq.read_table(f'{ROOT}/data/train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula',
                                                            'ionization_mode', 'instrument_type', 'adduct']).to_pandas()
OH = Chem.MolFromSmarts('[OX2H1]')
ALOH = Chem.MolFromSmarts('[CX4][OX2H1]')
COOH = Chem.MolFromSmarts('[CX3](=O)[OX2H1]')
SUGAR = Chem.MolFromSmarts('[OX2;R][CX4;R]1[OX2;R][CX4;R][CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]1[OX2]')
cache = {}
def facts(s):
    if s in cache:
        return cache[s]
    m = Chem.MolFromSmiles(s)
    if m is None:
        cache[s] = None; return None
    d = dict(n_oh=len(m.GetSubstructMatches(OH)), n_aloh=len(m.GetSubstructMatches(ALOH)), cooh=int(m.HasSubstructMatch(COOH)),
             sugar=int(m.HasSubstructMatch(SUGAR)))
    cache[s] = d; return d
keys = meta.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles', 'molecular_formula']]
by_formula = keys.groupby('molecular_formula').normalized_smiles.apply(list).to_dict()
rng = np.random.default_rng(0)
A = {}
for ad in ['[M-H2O+H]+', '[M-2H2O+H]+', '[M-H2O-H]-', '[M+H]+', '[M+Na]+', '[M+Cl]-', '[M+CH2O2-H]-', '[M-H]-']:
    g = meta[meta.adduct == ad].drop_duplicates('inchikey14')
    if len(g) > 3000:
        g = g.sample(3000, random_state=0)
    tru, alt = [], []
    for s, f in zip(g.normalized_smiles, g.molecular_formula):
        ft = facts(s)
        if ft is None:
            continue
        tru.append(ft)
        others = [x for x in by_formula.get(f, []) if x != s]
        if len(others) > 30:
            others = list(rng.choice(others, 30, replace=False))
        for o in others:
            fo = facts(o)
            if fo is not None:
                alt.append(fo)
    T, Al = pd.DataFrame(tru), pd.DataFrame(alt)
    A[ad] = dict(n_true=len(T), n_alt_same_formula=len(Al),
                 true_ge1_oh=round(float((T.n_oh >= 1).mean()), 3), alt_ge1_oh=round(float((Al.n_oh >= 1).mean()), 3) if len(Al) else None,
                 true_ge2_oh=round(float((T.n_oh >= 2).mean()), 3), alt_ge2_oh=round(float((Al.n_oh >= 2).mean()), 3) if len(Al) else None,
                 true_ge1_aliph_oh=round(float((T.n_aloh >= 1).mean()), 3), alt_ge1_aliph_oh=round(float((Al.n_aloh >= 1).mean()), 3) if len(Al) else None,
                 true_cooh=round(float(T.cooh.mean()), 3), alt_cooh=round(float(Al.cooh.mean()), 3) if len(Al) else None,
                 true_sugar=round(float(T.sugar.mean()), 3), alt_sugar=round(float(Al.sugar.mean()), 3) if len(Al) else None)
res['A_adduct_structure_constraints'] = A

# C) np-examples rare adducts per molecule
npx = meta[meta.ingest_lib == 'enveda-np-examples']
C = {}
for ad in ['[M-H2O+H]+', '[M-2H2O+H]+', '[M-H2O-H]-', '[M+Cl]-', '[M+K]+', '[M+NH4]+', '[M+Na]+', '[M+CH2O2-H]-']:
    ks = set(npx.loc[npx.adduct == ad, 'inchikey14'])
    only = sum(1 for k in ks if set(npx.loc[npx.inchikey14 == k, 'adduct']) == {ad})
    C[ad] = dict(n_molecules=len(ks), only_this_adduct=only)
res['C_np_examples_rare_adducts'] = C
wl = set(npx.loc[npx.adduct.isin(['[M-H2O+H]+', '[M-2H2O+H]+', '[M-H2O-H]-']), 'inchikey14'])
wlf = [facts(s) for s in npx[npx.inchikey14.isin(wl)].drop_duplicates('inchikey14').normalized_smiles]
res['C_np_waterloss_molecules_oh'] = dict(n=len(wlf), ge1_oh=sum(1 for f in wlf if f and f['n_oh'] >= 1),
                                          ge2_oh=sum(1 for f in wlf if f and f['n_oh'] >= 2), sugar=sum(1 for f in wlf if f and f['sugar']))

# B + D) spectra content (load peaks only for selected rows)
t = pq.read_table(f'{ROOT}/data/train.parquet', columns=['ingest_lib', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'ionization_mode',
                                                         'collision_energy_ev'],
                  filters=[('adduct', 'in', ['[M+Cl]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+H]+', '[M-H]-'])])
df = t.to_pandas()
def share(mz, it, targets, tol=0.006):
    mz = np.asarray(mz); it = np.asarray(it)
    if not len(mz) or it.sum() <= 0:
        return np.nan
    hit = np.zeros(len(mz), bool)
    for x in targets:
        hit |= np.abs(mz - x) <= tol
    return float(it[hit].sum() / it.sum())
def nfrag(mz, it, prec):
    mz = np.asarray(mz); it = np.asarray(it)
    if not len(mz):
        return 0
    it = it / it.max()
    return int(np.sum((mz < prec - 1.5) & (it >= 0.05)))
B = {}
for lib in ['enveda-np-examples', 'enveda-180', 'pluskal_ms2']:
    for ad in ['[M+Cl]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+H]+', '[M-H]-']:
        g = df[(df.ingest_lib == lib) & (df.adduct == ad)]
        if not len(g):
            continue
        if len(g) > 4000:
            g = g.sample(4000, random_state=0)
        d = {}
        if ad == '[M+Cl]-':
            cl = [share(m, i, [34.96885, 36.96590]) for m, i in zip(g.ms2_mzs, g.ms2_normalized_intensities)]
            mh = [share(m, i, [p - 34.969402 - 1.007276]) for m, i, p in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz)]
            d.update(cl_share_median=round(float(np.nanmedian(cl)), 3), cl_share_gt50=round(float(np.nanmean(np.array(cl) > 0.5)), 3),
                     mH_share_median=round(float(np.nanmedian(mh)), 3))
        if ad == '[M+CH2O2-H]-':
            mh = [share(m, i, [p - 46.005479]) for m, i, p in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz)]
            fo = [share(m, i, [44.99820]) for m, i in zip(g.ms2_mzs, g.ms2_normalized_intensities)]
            d.update(mH_share_median=round(float(np.nanmedian(mh)), 3), formate_ion_share_median=round(float(np.nanmedian(fo)), 4))
        pr = [share(m, i, [p]) for m, i, p in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz)]
        nf = [nfrag(m, i, p) for m, i, p in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz)]
        d.update(n=len(g), precursor_share_median=round(float(np.nanmedian(pr)), 3), n_frag_ge5pct_median=float(np.median(nf)),
                 frac_le2_fragments=round(float(np.mean(np.array(nf) <= 2)), 3))
        B[f'{lib}|{ad}'] = d
res['B_spectrum_informativeness'] = B
# D) isotope transmission, np-examples [M+H]+ and [M-H]-
g = df[(df.ingest_lib == 'enveda-np-examples') & df.adduct.isin(['[M+H]+', '[M-H]-'])]
rows = []
for m, i, p, ad in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz, g.adduct):
    m = np.asarray(m); i = np.asarray(i)
    def at(x, tol=0.008):
        h = np.abs(m - x) <= tol
        return float(i[h].max()) if h.any() else 0.0
    p0, p1, p2 = at(p), at(p + 1.003355), at(p + 1.99671)
    rows.append((ad, p0, p1, p2))
R = pd.DataFrame(rows, columns=['adduct', 'p0', 'p1', 'p2'])
R = R[R.p0 > 0]
res['D_isotopes_np_examples'] = dict(n_with_precursor_peak=int(len(R)), n_total=int(len(g)),
                                     frac_with_M1=round(float((R.p1 > 0).mean()), 3), frac_with_M2=round(float((R.p2 > 0).mean()), 3),
                                     median_M1_over_M0=round(float((R.p1 / R.p0)[R.p1 > 0].median()), 3) if (R.p1 > 0).any() else None)
json.dump(res, open(OUT, 'w'), indent=1, default=str)
print('done')
