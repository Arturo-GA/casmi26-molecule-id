"""C0 (linea C), censo previo al diseno: espectros timsTOF de train, paneles de la linea B y reserva sin hermanos.

    .venv\\Scripts\\python.exe -I -X utf8 experiments\\glacier_tims_c0_20261207\\census.py

Solo cuenta. No entrena ni mira resultados de ningun modelo. Lee la cache de sigbench (espectros del train oficial),
train_structs, pool_meta, los paneles de la linea B (private/panels.parquet) y sus andamios de train
(prep_cache/train_scaf.parquet); no escribe en esas carpetas.
Escribe results/census.json.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
T0 = time.time()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SB = ROOT / 'experiments' / 'sigbench_20261202' / 'data'
LB = ROOT / 'experiments' / 'fp_sim_teacher_b0_20261207'
TEST = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
        '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
LIB_E180, LIB_NPX, INSTR_TIMS = 0, 9, 0
TANI_SIB = 0.7
rep = {}


def log(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


meta = pd.read_parquet(SB / 'work' / 'spec_meta.parquet',
                       columns=['sid', 'lib', 'instr', 'adduct', 'mode', 'ce_mean', 'ce_n', 'n_clean'])
rep['train_spectra'] = int(len(meta))

# 1. timsTOF de train por libreria, modo y aducto
t = meta[meta.instr == INSTR_TIMS]
rep['timstof'] = {}
for lib, g in t.groupby('lib'):
    a = g.adduct.value_counts()
    modes = g.groupby('sid')['mode'].agg(lambda s: ','.join(str(x) for x in sorted(set(s))))
    rep['timstof'][int(lib)] = dict(
        spectra=int(len(g)), identities=int(g.sid.nunique()),
        mode={int(k): int(v) for k, v in g['mode'].value_counts().items()},
        adducts_top=a.head(15).astype(int).to_dict(),
        test_adducts={x: int(a.get(x, 0)) for x in TEST},
        identities_by_modes=modes.value_counts().astype(int).to_dict(),
        ce_mean_q05_25_50_75_95=np.nanpercentile(g.ce_mean.astype(float), [5, 25, 50, 75, 95]).round(1).tolist(),
        ce_n=g.ce_n.value_counts().astype(int).to_dict(),
        peaks_q05_25_50_75_95=np.nanpercentile(g.n_clean.astype(float), [5, 25, 50, 75, 95]).round(1).tolist())
log('timsTOF', {k: (v['spectra'], v['identities']) for k, v in rep['timstof'].items()})

# 2. paneles de la linea B: espectros por modo y aducto, e isomeros del pool
p = pd.read_parquet(LB / 'private' / 'panels.parquet')
pm = pd.read_parquet(SB / 'aux' / 'pool_meta.parquet', columns=['key', 'formula'])
iso = pm.groupby('formula').key.nunique()
pool_keys = set(pm.key)
m = meta[meta.sid.isin(set(p.sid)) & meta.adduct.isin(TEST)]
rep['panels'] = {}
for panel, g in p.groupby('panel'):
    mm = m[m.sid.isin(set(g.sid))]
    if panel != 'P3':
        mm = mm[mm.lib == LIB_E180]
    else:
        mm = mm[mm.lib == LIB_NPX]
    n_iso = np.array([iso.get(f, 0) for f in g.formula])
    rep['panels'][panel] = dict(
        molecules=int(len(g)),
        with_MH=int(mm[mm.adduct == '[M+H]+'].sid.nunique()),
        with_negative=int(mm[mm['mode'] == -1].sid.nunique()),
        with_MmH=int(mm[mm.adduct == '[M-H]-'].sid.nunique()),
        spectra_timstof=int(len(mm)), adducts=mm.adduct.value_counts().astype(int).to_dict(),
        pool_isomers_median=float(np.median(n_iso)), pool_isomers_q10_q90=np.percentile(n_iso, [10, 90]).tolist(),
        pool_isomers_lt4=int((n_iso < 4).sum()), truth_in_pool=int(g.ik14.isin(pool_keys).sum()))
log('paneles', {k: (v['molecules'], v['with_MH'], v['with_MmH']) for k, v in rep['panels'].items()})

# 3. reserva sin hermanos: identidades de enveda-180 con aductos del test que comparten andamio de Murcko con algun
#    panel, o con Tanimoto >= 0,7 (Morgan radio 2, 2048 bits) con alguno
ts = pd.read_parquet(SB / 'aux' / 'train_structs.parquet', columns=['sid', 'smiles'])
tsc = pd.read_parquet(LB / 'prep_cache' / 'train_scaf.parquet')
e = meta[(meta.lib == LIB_E180) & meta.adduct.isin(TEST)]
e_sids = np.array(sorted(set(e.sid)))
panel_sids = set(p.sid.astype(int))
scaf_of = dict(zip(tsc.sid.values, tsc.scaf.values))
pscaf = {scaf_of.get(s) for s in panel_sids} - {None, ''}
by_scaf = np.array([scaf_of.get(int(s)) in pscaf for s in e_sids])
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
smi = dict(zip(ts.sid.values, ts.smiles.values))


def fp(s):
    mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return gen.GetFingerprint(mol) if mol is not None else None


e_fp = [fp(smi.get(int(s))) for s in e_sids]
idx = np.array([i for i, f in enumerate(e_fp) if f is not None])
fps = [e_fp[i] for i in idx]
near = np.zeros(len(e_sids), bool)
for f in (fp(s) for s in p.smiles):
    if f is not None:
        sims = np.array(DataStructs.BulkTanimotoSimilarity(f, fps))
        near[idx[sims >= TANI_SIB]] = True
is_panel = np.isin(e_sids, list(panel_sids))
out = is_panel | by_scaf | near
keep = set(e_sids[~out])
k = e[e.sid.isin(keep)]
rep['reserve'] = dict(
    e180_test_adduct_identities=int(len(e_sids)), e180_test_adduct_spectra=int(len(e)),
    panel_scaffolds=int(len(pscaf)), share_scaffold=int(by_scaf.sum()), tanimoto_ge_07=int(near.sum()),
    excluded=int(out.sum()), kept_identities=int(len(keep)),
    kept_spectra_by_adduct=k.adduct.value_counts().astype(int).to_dict(),
    kept_identities_negative=int(k[k['mode'] == -1].sid.nunique()),
    kept_identities_MH=int(k[k.adduct == '[M+H]+'].sid.nunique()))
log('reserva', rep['reserve'])

# 4. test visible (filas de enveda-180): mezcla de aductos y modos, solo como referencia de formato
tv = pd.read_parquet(ROOT / 'data' / 'test.parquet', columns=['molecule_id', 'adduct', 'ionization_mode', 'collision_energy_ev'])
mm2 = tv.groupby('molecule_id').ionization_mode.agg(lambda s: ','.join(sorted(set(s))))
rep['visible_test'] = dict(rows=int(len(tv)), molecules=int(tv.molecule_id.nunique()),
                           adducts=tv.adduct.value_counts().astype(int).to_dict(),
                           molecules_by_modes=mm2.value_counts().astype(int).to_dict(),
                           energies_per_spectrum=tv.collision_energy_ev.map(len).value_counts().astype(int).to_dict())
rep['seconds'] = round(time.time() - T0, 1)
(HERE / 'results').mkdir(exist_ok=True)
(HERE / 'results' / 'census.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
log('escrito results/census.json')
