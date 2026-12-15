"""B0: contracts of the prepared data, checked on this PC before anything goes to the pod (CPU, read only).

    .venv\\Scripts\\python.exe -X utf8 experiments\\fp_sim_teacher_b0_20261207\\check_contracts.py
  C1  no panel molecule and no panel scaffold among the real training/validation spectra (all arms);
  C2  no panel molecule in either simulated library; the MS library has no P1/P1b/P2 scaffold and no structure with
      Tanimoto >= 0.7 (Morgan radius 2, 2048 bits) with them (recomputed from scratch on every MS structure);
  C3  panels: sizes, P1 identical to the clean line-A panel, every molecule has [M+H]+ spectra whose precursor matches
      its exact mass + proton (none beyond 50 ppm; the count beyond 20 ppm is reported), formulas in the payload equal
      the private table, ids carry no identity;
  C4  the FRIGID length-model structures share no scaffold with any panel;
  C5  payload sha256 equal to the manifest written by prepare.py.
Writes results/check_contracts.json and exits with an error if any contract fails.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAY, PRIV = HERE / 'payload', HERE / 'private'
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
PROTON = 1.007276


def scaf(smi, key):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return key
    try:
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    except Exception:
        s = ''
    return s or key


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    out, bad = {}, []
    P = pd.read_parquet(PRIV / 'panels.parquet')
    pkeys = set(P.ik14)
    dec = P[P.panel.isin(['P1', 'P1b', 'P2'])]
    pscaf, dscaf = set(P.scaffold), set(dec.scaffold)

    # C1 real spectra
    r = pq.read_table(PAY / 'real_slim.parquet', columns=['ik14', 'smiles', 'fold']).to_pandas()
    mol = r.drop_duplicates('ik14')
    ts = pd.read_parquet(ROOT / 'experiments' / 'sigbench_20261202' / 'data' / 'aux' / 'train_structs.parquet', columns=['inchikey14', 'sid'])
    tsc = pd.read_parquet(HERE / 'prep_cache' / 'train_scaf.parquet')
    assert (tsc.sid.values == ts.sid.values).all()   # train_scaf.parquet is row-aligned with train_structs
    sc_of = dict(zip(ts.inchikey14, tsc.scaf.values))
    real_sc = {sc_of[k] for k in mol.ik14}
    out['C1'] = dict(spectra=int(len(r)), molecules=int(len(mol)), panel_keys_in_real=len(pkeys & set(mol.ik14)), panel_scaffolds_in_real=len(pscaf & real_sc),
                     folds=r.fold.value_counts().to_dict())
    if out['C1']['panel_keys_in_real'] or out['C1']['panel_scaffolds_in_real']:
        bad.append('C1')
    print('C1', out['C1'], flush=True)

    # C2 simulated libraries
    s = pq.read_table(PAY / 'sim_slim.parquet', columns=['ik14', 'smiles', 'lib']).to_pandas().drop_duplicates('ik14')
    ms = s[s.lib == 'sim_ms']
    ms_sc = {scaf(a, b) for a, b in zip(ms.smiles, ms.ik14)}
    fps = [GEN.GetFingerprint(m) if m is not None else DataStructs.ExplicitBitVect(2048) for m in (Chem.MolFromSmiles(x) for x in ms.smiles)]
    worst = 0.0
    n_ge07 = 0
    for smi in dec.smiles:
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(GEN.GetFingerprint(Chem.MolFromSmiles(smi)), fps))
        worst = max(worst, float(sims.max()))
        n_ge07 += int((sims >= 0.7).sum())
    out['C2'] = dict(structures=int(len(s)), by_lib=s.lib.value_counts().to_dict(), panel_keys_in_sim=len(pkeys & set(s.ik14)),
                     ms_scaffolds_shared_with_decision_panels=len(dscaf & ms_sc), ms_pairs_tanimoto_ge07=n_ge07, ms_max_tanimoto_to_decision_panels=worst)
    if out['C2']['panel_keys_in_sim'] or out['C2']['ms_scaffolds_shared_with_decision_panels'] or n_ge07:
        bad.append('C2')
    print('C2', out['C2'], flush=True)

    # C3 panels
    p1 = pd.read_parquet(ROOT / 'experiments' / 'parent_anchor_e2e_20261206' / 'p2_queries.parquet')
    sp = pq.read_table(PAY / 'panel_spectra.parquet', columns=['molecule_id', 'adduct', 'precursor_mz']).to_pandas()
    fm = pd.read_parquet(PAY / 'panel_formulas.parquet')
    mass = {r.molecule_id: ExactMolWt(Chem.MolFromSmiles(r.smiles)) for r in P.itertuples(index=False)}
    ppm = (sp.precursor_mz - sp.molecule_id.map(mass) - PROTON).abs() / sp.precursor_mz * 1e6
    out['C3'] = dict(sizes=P.panel.value_counts().to_dict(), p1_identical=sorted(P[P.panel == 'P1'].sid) == sorted(p1.query_sid),
                     molecules_with_spectra=int(sp.molecule_id.nunique()), adducts=sp.adduct.value_counts().to_dict(), precursor_ppm_max=float(ppm.max()),
                     spectra_over_20ppm=int((ppm > 20).sum()), spectra_over_50ppm=int((ppm > 50).sum()), formulas_equal=bool((fm.set_index('molecule_id').formula == P.set_index('molecule_id').formula).all()),
                     ids_only_panel_and_number=bool(P.molecule_id.str.fullmatch(r'P(1|1b|2|3)_\d{3}').all()))
    if not (out['C3']['p1_identical'] and out['C3']['molecules_with_spectra'] == len(P) and out['C3']['formulas_equal'] and out['C3']['ids_only_panel_and_number']
            and set(out['C3']['adducts']) == {'[M+H]+'} and out['C3']['spectra_over_50ppm'] == 0):
        bad.append('C3')
    print('C3', out['C3'], flush=True)

    # C4 length-model structures
    ls = [x for x in (PAY / 'len_train_smiles.txt').read_text(encoding='utf-8').split() if x]
    lsc = {scaf(x, x) for x in ls}
    out['C4'] = dict(structures=len(ls), panel_scaffolds=len(lsc & pscaf))
    if out['C4']['panel_scaffolds']:
        bad.append('C4')
    print('C4', out['C4'], flush=True)

    # C5 manifest
    man = json.loads((PAY / 'MANIFEST.json').read_text(encoding='utf-8'))['sha256']
    diff = [f for f, h in man.items() if sha(PAY / f) != h]
    out['C5'] = dict(files=len(man), different=diff)
    if diff:
        bad.append('C5')
    print('C5', out['C5'], flush=True)

    out['failed'] = bad
    (HERE / 'results' / 'check_contracts.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    print('CONTRACTS', 'PASS' if not bad else f'FAIL {bad}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
