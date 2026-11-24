"""Read-only census for the acquisition/metadata lens (no project file is written).
1) adduct counts in train (overall, timsTOF) and visible test
2) precursor error (ppm) of timsTOF libraries by polarity / adduct
3) simulation of the hidden-test electron correction on the organizer NP examples against the 0.509 mass prior / rank-1 rule
4) collision-energy formats (number of steps, values) np-examples vs enveda-180 vs visible test
"""
import sys, json
import numpy as np, pandas as pd, pyarrow.parquet as pq

ROOT = sys.argv[1]
OUT = sys.argv[2]
cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula', 'ionization_mode', 'instrument_type', 'adduct',
        'precursor_mz', 'precursor_error_ppm', 'num_peaks', 'base_peak_intensity', 'collision_energy_ev']
tr = pq.read_table(f'{ROOT}/data/train.parquet', columns=cols).to_pandas()
res = {}
res['n_train'] = len(tr)
res['adduct_counts_train'] = tr.adduct.value_counts().head(40).to_dict()
tims = tr[tr.instrument_type.astype(str).str.contains('tims', case=False, na=False)]
res['instrument_types_tims'] = tims.instrument_type.value_counts().to_dict()
res['adduct_counts_timsTOF_by_lib'] = {lib: g.adduct.value_counts().to_dict() for lib, g in tims.groupby('ingest_lib')}
for a in ['[M+Cl]-', '[M-H2O-H]-', '[M-2H2O+H]+', '[M+K]+', '[M+CH2O2-H]-']:
    g = tr[tr.adduct == a]
    res[f'libs_with_{a}'] = g.ingest_lib.value_counts().head(12).to_dict()
    res[f'n_keys_{a}'] = int(g.inchikey14.nunique())

# 2) precursor error of timsTOF libraries
def q(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x):
        return {}
    p = np.percentile(x, [2.5, 10, 25, 50, 75, 90, 97.5])
    return dict(n=int(len(x)), p2_5=round(p[0], 2), p10=round(p[1], 2), p25=round(p[2], 2), median=round(p[3], 2), p75=round(p[4], 2),
                p90=round(p[5], 2), p97_5=round(p[6], 2), mad=round(float(np.median(np.abs(x - p[3]))), 2),
                frac_abs_gt3=round(float(np.mean(np.abs(x) > 3)), 3), frac_abs_gt5=round(float(np.mean(np.abs(x) > 5)), 3))
err = {}
for lib in ['enveda-np-examples', 'enveda-180']:
    g = tr[tr.ingest_lib == lib]
    for pol, gg in g.groupby('ionization_mode'):
        err[f'{lib}|{pol}'] = q(gg.precursor_error_ppm)
    for ad, gg in g.groupby('adduct'):
        if len(gg) >= 20:
            err[f'{lib}|{ad}'] = q(gg.precursor_error_ppm)
for lib, g in tr.groupby('ingest_lib'):
    err[f'ALL|{lib}'] = q(g.precursor_error_ppm)
res['precursor_error_ppm'] = err

# 3) electron-correction simulation on the NP examples, against cell 23 / cell 26 of the 0.509 notebook
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*')
ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
       '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}       # cell 23 table (water losses missing)
ADD_FULL = dict(ADD, **{'[M-H2O+H]+': 1.007276 - 18.010565, '[M-2H2O+H]+': 1.007276 - 36.02113, '[M-H2O-H]-': -1.007276 - 18.010565})
E = 0.000548
npx = tr[tr.ingest_lib == 'enveda-np-examples'].copy()
mass = {}
for s in npx.normalized_smiles.unique():
    m = Chem.MolFromSmiles(s)
    mass[s] = Descriptors.ExactMolWt(m) if m is not None else np.nan
npx['M'] = npx.normalized_smiles.map(mass)
sim = {}
for tag, shift_pos, table in (('train_like', 0.0, ADD), ('hidden_like', E, ADD), ('hidden_like_fulltable', E, ADD_FULL)):
    d = npx.copy()
    d['prec'] = d.precursor_mz - np.where(d.ionization_mode == 'positive', shift_pos, 0.0)
    d['nm'] = d.prec - d.adduct.map(table)
    d = d[np.isfinite(d.nm) & (d.nm > 50)]
    per = d.groupby('inchikey14').agg(nm=('nm', 'median'), M=('M', 'first'),
                                      allpos=('ionization_mode', lambda x: bool((x == 'positive').all())),
                                      allneg=('ionization_mode', lambda x: bool((x == 'negative').all())))
    per['ppm'] = (per.M - per.nm) / per.nm * 1e6
    out = {}
    for name, sub in (('all', per), ('all_positive', per[per.allpos]), ('all_negative', per[per.allneg]),
                      ('mixed', per[~per.allpos & ~per.allneg])):
        x = sub.ppm.values
        dctr = np.abs(x - (-1.5))
        out[name] = dict(n=int(len(x)), ppm=q(x), d_center_gt3_penalised=round(float(np.mean(dctr > 3)), 3),
                         d_center_gt5_rank1_rule=round(float(np.mean(dctr > 5)), 3), n_rank1_rule=int(np.sum(dctr > 5)),
                         d_center_gt8_fullpen=round(float(np.mean(dctr > 8)), 3))
    sim[tag] = out
    # per-spectrum view too (error of each spectrum's neutral mass)
    x = ((d.M - d.nm) / d.nm * 1e6).values
    sim[tag]['per_spectrum_by_polarity'] = {p: q(((g.M - g.nm) / g.nm * 1e6).values) for p, g in d.groupby('ionization_mode')}
res['np_examples_electron_sim'] = sim
# polarity-specific centres that would be implied for the hidden test
d = npx.copy(); d['prec'] = d.precursor_mz - np.where(d.ionization_mode == 'positive', E, 0.0); d['nm'] = d.prec - d.adduct.map(ADD_FULL)
d['ppm'] = (d.M - d.nm) / d.nm * 1e6
res['np_examples_hidden_like_ppm_by_adduct'] = {a: q(g.ppm) for a, g in d.groupby('adduct')}

# 4) collision energy formats
def ce_desc(df):
    n = df.collision_energy_ev.map(lambda v: 0 if v is None else len(v))
    vals = df.collision_energy_ev.map(lambda v: str(tuple(float(x) for x in np.round(v, 1))) if v is not None and len(v) else '()')
    return dict(n_steps=n.value_counts().sort_index().to_dict(), top_values=vals.value_counts().head(15).astype(int).to_dict())
res['ce_np_examples'] = ce_desc(npx)
res['ce_enveda180'] = ce_desc(tr[tr.ingest_lib == 'enveda-180'])
res['ce_train_all_nsteps'] = tr.collision_energy_ev.map(lambda v: 0 if v is None else len(v)).value_counts().sort_index().to_dict()

te = pd.read_parquet(f'{ROOT}/data/test.parquet', columns=['molecule_id', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz',
                                                           'collision_energy_ev', 'base_peak_intensity'])
res['test_visible'] = dict(n=len(te), n_mol=int(te.molecule_id.nunique()), adducts=te.adduct.value_counts().to_dict(),
                           instruments=te.instrument_type.value_counts().to_dict(),
                           spectra_per_mol=te.groupby('molecule_id').size().describe().round(2).to_dict(),
                           ce=ce_desc(te))
pol = te.groupby('molecule_id').ionization_mode.agg(lambda x: 'pos' if (x == 'positive').all() else 'neg' if (x == 'negative').all() else 'mixed')
res['test_visible']['polarity_mix'] = pol.value_counts().to_dict()
pol_np = npx.groupby('inchikey14').ionization_mode.agg(lambda x: 'pos' if (x == 'positive').all() else 'neg' if (x == 'negative').all() else 'mixed')
res['np_examples_polarity_mix'] = pol_np.value_counts().to_dict()
res['np_examples_spectra_per_mol'] = npx.groupby('inchikey14').size().describe().round(2).to_dict()
res['np_examples_adducts_per_mol'] = npx.groupby('inchikey14').adduct.nunique().value_counts().sort_index().to_dict()
json.dump(res, open(OUT, 'w'), indent=1, default=str)
print('done')
