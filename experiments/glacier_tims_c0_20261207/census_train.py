"""C0 (linea C), censo del conjunto de entrenamiento: espectros de una sola energia de enveda-180 con aductos del test,
tras la reserva sin hermanos de PROTOCOL 4.4, y unidades (identidad, aducto) que MAGMa tendria que fragmentar.

    .venv\\Scripts\\python.exe -I -X utf8 experiments\\glacier_tims_c0_20261207\\census_train.py

Repite la reserva de census.py (misma regla) y solo cuenta. No entrena ni mira resultados de ningun modelo.
Escribe results/census_train.json.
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
LIB_E180, TANI_SIB = 0, 0.7


def log(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


meta = pd.read_parquet(SB / 'work' / 'spec_meta.parquet', columns=['sid', 'lib', 'adduct', 'mode', 'ce_mean', 'ce_n'])
p = pd.read_parquet(LB / 'private' / 'panels.parquet')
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
out = np.isin(e_sids, list(panel_sids)) | by_scaf | near
keep = set(e_sids[~out])
k = e[e.sid.isin(keep)]
log('reserva: quedan', len(keep), 'identidades,', len(k), 'espectros')

single = k[k.ce_n == 1]
units = single.groupby(['sid', 'adduct']).agg(spectra=('ce_mean', 'size'), energies=('ce_mean', 'nunique'))
heavy = {}
for s in single.sid.unique():
    mol = Chem.MolFromSmiles(smi.get(int(s), '')) if isinstance(smi.get(int(s)), str) else None
    heavy[int(s)] = mol.GetNumHeavyAtoms() if mol is not None else -1
ha = pd.Series(heavy)
rep = dict(
    kept_identities=int(len(keep)), kept_spectra=int(len(k)),
    kept_spectra_by_ce_n={int(a): int(b) for a, b in k.ce_n.value_counts().items()},
    single_energy_spectra_by_adduct=single.adduct.value_counts().astype(int).to_dict(),
    single_energy_ce_values=single.ce_mean.round(1).value_counts().head(10).astype(int).to_dict(),
    units_by_adduct=units.reset_index().adduct.value_counts().astype(int).to_dict(),
    units_total=int(len(units)),
    unit_spectra_q50_q90=np.percentile(units.spectra, [50, 90]).tolist(),
    unit_energies=units.energies.value_counts().astype(int).to_dict(),
    identities_with_units=int(single.sid.nunique()),
    identities_with_negative_units=int(single[single['mode'] == -1].sid.nunique()),
    heavy_atoms_q05_50_95=np.percentile(ha[ha > 0], [5, 50, 95]).tolist(),
    heavy_atoms_gt100=int((ha > 100).sum()), unparsable=int((ha < 0).sum()))
rep['seconds'] = round(time.time() - T0, 1)
(HERE / 'results' / 'census_train.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding='utf-8')
log(json.dumps(rep, ensure_ascii=False))
