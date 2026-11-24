"""Sensitivity checks on items the audit's numbers depend on (code-level details found while reading the decoded code)."""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

OUT = r'C:\Users\Arturo\AppData\Local\Temp\claude\eb800354dc7f5661\bdeb9e28-9b75-4666-9d53-2a188cb062a0\scratchpad\a2_verify'
df = pd.read_pickle(OUT + r'\np_rows.pkl')
df['pos'] = df.ionization_mode.values == 'positive'
df['mode'] = np.where(df.pos, 1, -1)
mine = pd.read_csv(OUT + r'\my_molecules.csv')
ELECTRON = 0.00054858
D = {'[M+H]+': 1.00727645, '[M+NH4]+': 18.03382555, '[M+Na]+': 22.98922070, '[M+K]+': 38.96315810,
     '[M-H2O+H]+': -17.00328823, '[M-2H2O+H]+': -35.01385292, '[M-H]-': -1.00727645, '[M-H2O-H]-': -19.01784114,
     '[M+CH2O2-H]-': 44.99820285, '[M+Cl]-': 34.96940126}
# fe_v4/v1engine.py L28-37 (engine v6.3 merged-view adduct tie-break)
ADDUCT_TRAIN_COUNT = {"[M+H]+": 1324585, "[M-H]-": 465688, "[M+Na]+": 178092, "[M+CH2O2-H]-": 83188, "[M+NH4]+": 53452,
                      "[M+Cl]-": 27511, "[M-H2O+H]+": 21682, "[M+K]+": 18955, "[M-2H2O+H]+": 3439, "[M-H2O-H]-": 285}
M = {k: Descriptors.ExactMolWt(Chem.MolFromSmiles(g.normalized_smiles.iloc[0])) for k, g in df.groupby('inchikey14', sort=False)}

# 0) protocol data line: molecules per number of distinct adducts
print('distinct adducts per molecule', df.groupby('inchikey14').adduct.nunique().value_counts().sort_index().to_dict())

# 1) chem.py-derived adduct deltas vs the 8-decimal Anexo A table
MASS = dict(H=1.00782503207, N=14.0030740048, O=15.9949146196, Na=22.9897692809, K=38.96370668, Cl=34.96885268, C=12.0)
E = 0.00054857990
H2O = 2 * MASS['H'] + MASS['O']
chem = {'[M+H]+': MASS['H'] - E, '[M+NH4]+': MASS['N'] + 4 * MASS['H'] - E, '[M+Na]+': MASS['Na'] - E, '[M+K]+': MASS['K'] - E,
        '[M-H2O+H]+': MASS['H'] - H2O - E, '[M-2H2O+H]+': MASS['H'] - 2 * H2O - E, '[M-H]-': -MASS['H'] + E,
        '[M-H2O-H]-': -MASS['H'] - H2O + E, '[M+CH2O2-H]-': MASS['C'] + MASS['H'] + 2 * MASS['O'] + E, '[M+Cl]-': MASS['Cl'] + E}
print('max |Anexo A - chem.py-derived| delta (Da):', max(abs(D[a] - chem[a]) for a in D))
for a in D:
    if abs(D[a] - chem[a]) > 1e-9:
        print('   ', a, D[a], chem[a])

# 2) the molecule whose per-polarity merged verdict depends on the 16-spectrum cap
k = 'HELXLJCILKEWJH'
g = df[df.inchikey14 == k]
print('\n', k, 'M', M[k], 'n', len(g))
for j, (a, p, md) in enumerate(zip(g.adduct, g.precursor_mz, g['mode'])):
    print('   ', j, md, a, round(p, 5), 'nm', round(p - D[a], 5))
for lim in (16, None):
    for md in (1, -1):
        sub = g.iloc[:lim]
        sub = sub[sub['mode'] == md]
        if not len(sub):
            continue
        ads = sub.adduct.tolist(); pm = float(np.median(sub.precursor_mz)); ad = max(ads, key=ads.count)
        print('   cap', lim, 'mode', md, 'n', len(sub), 'counts', pd.Series(ads).value_counts().to_dict(), 'majority', ad,
              'median prec', round(pm, 5), 'implied - M (Da)', round(pm - D[ad] - M[k], 5))

# 3) tie-break sensitivity of the per-polarity merged verdict (first occurrence vs ADDUCT_TRAIN_COUNT), first 16 and all spectra
for conv in ('train', 'hidden'):
    prec_all = df.precursor_mz.values - np.where((conv == 'hidden') & df.pos.values, ELECTRON, 0.0)
    res = {}
    for lim in (16, None):
        n_first = n_train = n_any_tie = n_tie_dep = 0
        for k, idx in df.groupby('inchikey14', sort=False).indices.items():
            idx = np.sort(idx)[:lim]
            inc_f = inc_t = tie = False
            for md in (1, -1):
                gi = [i for i in idx if df['mode'].values[i] == md]
                if not gi:
                    continue
                ads = [df.adduct.values[i] for i in gi]
                pm = float(np.median([prec_all[i] for i in gi]))
                cnt = pd.Series(ads).value_counts()
                best = cnt.max()
                tied = [a for a in dict.fromkeys(ads) if cnt[a] == best]
                if len(tied) > 1:
                    tie = True
                adf = max(ads, key=ads.count)
                adt = min(tied, key=lambda a: (-ADDUCT_TRAIN_COUNT.get(a, 0), a))
                mix = len(set(ads)) > 1
                if mix and abs(pm - D[adf] - M[k]) > 0.01:
                    inc_f = True
                if mix and abs(pm - D[adt] - M[k]) > 0.01:
                    inc_t = True
            n_first += inc_f; n_train += inc_t; n_any_tie += tie; n_tie_dep += (inc_f != inc_t)
        res[lim] = dict(first_occurrence=n_first, train_count_tiebreak=n_train, molecules_with_tie=n_any_tie, verdict_depends_on_tiebreak=n_tie_dep)
    print('\nmerged per-polarity', conv, res)

# 4) Engine-1 frag2 partner peaks through the real peak chain: Engine.prepare (first 16 spectra, clean_peaks floor 0.001,
#    top 512, mz <= prec + 2, float32, it/max) -> frag2._peaks prep_query(0.002, 128)


def clean_peaks(mz, it, prec, floor=0.001, topk=512, over=2.0):
    ok0 = mz <= prec + over
    if not len(mz):
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mx = it[ok0].max() if ok0.any() else 0.0
    if mx <= 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    idx = np.flatnonzero(ok0 & (it >= floor * mx) & (mz > 0))
    if len(idx) > topk:
        o = np.argsort(it[idx], kind='quicksort')[len(idx) - topk:]
        idx = idx[o]
    idx = idx[np.argsort(mz[idx], kind='mergesort')]
    return mz[idx].astype(np.float32), (it[idx] / mx).astype(np.float32)


def prep_query(mz, it, floor=0.002, topk=128):
    mx = it.max() if len(it) else 0.0
    if mx <= 0:
        return np.zeros(0), np.zeros(0)
    idx = np.flatnonzero(it >= floor * mx)
    if len(idx) > topk:
        o = np.argsort(it[idx])[len(idx) - topk:]
        idx = np.sort(idx[o])
    return mz[idx], it[idx]


for conv in ('train', 'hidden'):
    prec_all = df.precursor_mz.values - np.where((conv == 'hidden') & df.pos.values, ELECTRON, 0.0)
    m = mine[mine.conv == conv].set_index('inchikey14')
    for tag, adw, lm, cap in (('NH4', '[M+NH4]+', 17.026549, 'ART_NH4_truth_has_cap'), ('FA', '[M+CH2O2-H]-', 46.005479, 'ART_FA_truth_has_cap')):
        raw, chain = set(), set()
        for k, idx in df.groupby('inchikey14', sort=False).indices.items():
            idx = np.sort(idx)
            for pos_, i in enumerate(idx):
                if df.adduct.values[i] != adw:
                    continue
                p = prec_all[i]
                mz = np.asarray(df.ms2_mzs.values[i], np.float64); it = np.asarray(df.ms2_normalized_intensities.values[i], np.float64)
                tol = max(0.005, p * 10e-6)
                hit = lambda arr: bool(((np.abs((p - arr) - lm) <= tol) & ((p - arr) > 10.0)).any())
                if hit(mz):
                    raw.add(k)
                if pos_ < 16:
                    cm, ci = clean_peaks(mz, it, p)
                    qm, qi = prep_query(cm.astype(np.float64), ci.astype(np.float64))
                    if hit(qm):
                        chain.add(k)
        lacks_raw = sum(1 for k in raw if not m.loc[k, cap]); lacks_chain = sum(1 for k in chain if not m.loc[k, cap])
        print(f'\nART {tag} {conv}: partner raw {len(raw)} (truth lacks cap {lacks_raw}); after Engine.prepare+prep_query '
              f'{len(chain)} (truth lacks cap {lacks_chain}); lost: {sorted(raw - chain)}')

# 5) why the 9 hidden-convention VT exclusions happen
for conv in ('train', 'hidden'):
    m = mine[mine.conv == conv]
    ex = m.loc[~m.VT_keep, ['inchikey14', 'target_ppm', 'n_spectra']]
    print(f'\nVT excluded ({conv}):')
    for k, tp, n in ex.values:
        ads = df.loc[df.inchikey14 == k, 'adduct'].value_counts().to_dict()
        other = mine[(mine.inchikey14 == k) & (mine.conv != conv)].iloc[0]
        print(f'   {k} target_ppm {tp:+.2f} n {n} adducts {ads} | other convention target_ppm {other.target_ppm:+.2f} keep {other.VT_keep}')
