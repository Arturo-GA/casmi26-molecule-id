"""Order sensitivity: NP rows are sorted by adduct string inside each molecule; the visible test is sorted by spectrum_id
(effectively random adduct order). Exact expectations under a uniformly random within-molecule order, plus min / max."""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

OUT = r'C:\Users\Arturo\AppData\Local\Temp\claude\eb800354dc7f5661\bdeb9e28-9b75-4666-9d53-2a188cb062a0\scratchpad\a2_verify'
df = pd.read_pickle(OUT + r'\np_rows.pkl')
ELECTRON = 0.00054858
D = {'[M+H]+': 1.00727645, '[M+NH4]+': 18.03382555, '[M+Na]+': 22.98922070, '[M+K]+': 38.96315810,
     '[M-H2O+H]+': -17.00328823, '[M-2H2O+H]+': -35.01385292, '[M-H]-': -1.00727645, '[M-H2O-H]-': -19.01784114,
     '[M+CH2O2-H]-': 44.99820285, '[M+Cl]-': 34.96940126}
M = {k: Descriptors.ExactMolWt(Chem.MolFromSmiles(g.normalized_smiles.iloc[0])) for k, g in df.groupby('inchikey14', sort=False)}
rng = np.random.default_rng(0)

for conv in ('train', 'hidden'):
    prec_all = df.precursor_mz.values - np.where((conv == 'hidden') & (df.ionization_mode.values == 'positive'), ELECTRON, 0.0)
    e2 = dict(file=0, exp=0.0, min=0, max=0)
    pp = dict(file=0, exp=0.0, min=0, max=0)
    lot = dict(file=0, exp=0.0, min=0, max=0)
    sims_e2, sims_pp = [], []
    groups = list(df.groupby('inchikey14', sort=False).indices.items())
    for k, idx in groups:
        idx = np.sort(idx)
        ads = df.adduct.values[idx]; p = prec_all[idx]; md = np.where(df.ionization_mode.values[idx] == 'positive', 1, -1)
        # Engine 2 (pv_fp.molecule_logits L177-180): median of all precursors (float32), adduct of the first row
        pm = float(np.median(p.astype(np.float32)))
        bad = np.array([abs(pm - D[a] - M[k]) > 0.01 for a in ads])
        e2['file'] += bad[0]; e2['exp'] += bad.mean(); e2['min'] += bad.all(); e2['max'] += bad.any()
        # per-polarity merged item, first-occurrence majority (all spectra; the 16-cap only matters for one molecule)
        pc = 1.0; anyc = True; allc_bad = False; any_bad = False; file_bad = False
        prob_cons = []
        for m_ in (1, -1):
            g = np.flatnonzero(md == m_)
            if not len(g):
                continue
            gad = list(ads[g]); gp = float(np.median(p[g]))
            cnt = pd.Series(gad).value_counts(); best = cnt.max()
            tied = [a for a in dict.fromkeys(gad) if cnt[a] == best]
            mix = len(set(gad)) > 1
            badset = [mix and abs(gp - D[a] - M[k]) > 0.01 for a in tied]
            file_bad |= badset[0]                      # file order: first occurrence = first in dict.fromkeys order
            prob_cons.append(1.0 - np.mean(badset))
            any_bad |= any(badset)
            allc_bad |= all(badset)
        pp['file'] += file_bad; pp['exp'] += 1.0 - np.prod(prob_cons); pp['min'] += allc_bad; pp['max'] += any_bad
        # LOTUS: first spectrum's neutral mass +-15 ppm (nm > 50)
        nm = p - np.array([D[a] for a in ads])
        lbad = np.array([not (x > 50 and abs(M[k] - x) <= x * 15e-6) for x in nm])
        lot['file'] += lbad[0]; lot['exp'] += lbad.mean(); lot['min'] += lbad.all(); lot['max'] += lbad.any()
    # Monte Carlo check of the Engine-2 expectation and a 90% band, 2000 random within-molecule orders
    for _ in range(2000):
        n = 0
        for k, idx in groups:
            idx = np.sort(idx); ads = df.adduct.values[idx]; p = prec_all[idx]
            pm = float(np.median(p.astype(np.float32)))
            a0 = ads[rng.integers(len(ads))]
            n += abs(pm - D[a0] - M[k]) > 0.01
        sims_e2.append(n)
    print(conv, 'Engine-2 merged inconsistent: file(alphabetical) %d, expected under random order %.1f (MC mean %.1f, 5-95%% %d-%d), min %d, max %d'
          % (e2['file'], e2['exp'], np.mean(sims_e2), np.percentile(sims_e2, 5), np.percentile(sims_e2, 95), e2['min'], e2['max']))
    print(conv, 'per-polarity merged inconsistent (all spectra): file %d, expected %.2f, min %d, max %d' % (pp['file'], pp['exp'], pp['min'], pp['max']))
    print(conv, 'LOTUS excluded: file %d, expected %.2f, min %d, max %d' % (lot['file'], lot['exp'], lot['min'], lot['max']))
