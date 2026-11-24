"""Read-only check: do water-loss precursor adducts ([M-H2O+H]+, [M-2H2O+H]+, [M-H2O-H]-) imply an aliphatic OH or a
carboxyl in the true structure, and how many same-formula train isomers lack one (the filter's power)?
Also: adduct counts in the organizer's NP examples. Writes census_waterloss.json next to this script."""
import json, os, time
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
ROOT = r'C:/Kaggle/CASMI 2026'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'census_waterloss.json')
t0 = time.time()
t = pd.read_parquet(os.path.join(ROOT, 'data/train.parquet'), columns=['ingest_lib', 'normalized_smiles', 'inchikey14', 'molecular_formula', 'adduct'])
WL = ['[M-H2O+H]+', '[M-2H2O+H]+', '[M-H2O-H]-']
res = {'adduct_counts_np_examples': t[t.ingest_lib == 'enveda-np-examples'].adduct.value_counts().to_dict()}
npx = t[t.ingest_lib == 'enveda-np-examples']
res['np_examples_molecules_with_waterloss'] = int(npx[npx.adduct.isin(WL)].inchikey14.nunique())
S = t.groupby('inchikey14', sort=False).agg(smiles=('normalized_smiles', 'first'), formula=('molecular_formula', 'first'))
q_aliph_oh = Chem.MolFromSmarts('[CX4;!$(C=*)]-[OX2H1]')        # sp3 carbon bearing OH (alcohols, sugars)
q_cooh = Chem.MolFromSmarts('[CX3](=O)[OX2H1,OX1-]')
q_any_oh = Chem.MolFromSmarts('[#6]-[OX2H1]')                    # includes phenols and enols
def feats(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    return (len(m.GetSubstructMatches(q_aliph_oh)), len(m.GetSubstructMatches(q_cooh)), len(m.GetSubstructMatches(q_any_oh)))
for ad in WL:
    keys = t.loc[t.adduct == ad, 'inchikey14'].unique()
    libs = t.loc[t.adduct == ad, 'ingest_lib'].value_counts().head(6).to_dict()
    F = [feats(S.smiles.get(k)) for k in keys]
    F = [f for f in F if f is not None]
    need = 2 if ad == '[M-2H2O+H]+' else 1
    a = np.array(F) if F else np.zeros((0, 3))
    ok_strict = (a[:, 0] + a[:, 1] >= need) if len(a) else np.zeros(0, bool)
    ok_loose = (a[:, 2] + a[:, 1] >= need) if len(a) else np.zeros(0, bool)
    # filter power on same-formula train isomers (proxy for a candidate window)
    forms = set(S.loc[[k for k in keys if k in S.index], 'formula'])
    iso = S[S.formula.isin(forms) & ~S.index.isin(set(keys))].sample(n=min(20000, int((S.formula.isin(forms) & ~S.index.isin(set(keys))).sum())), random_state=0)
    G = [feats(s) for s in iso.smiles.values]
    G = np.array([g for g in G if g is not None]) if G else np.zeros((0, 3))
    iso_fail_strict = float(((G[:, 0] + G[:, 1]) < need).mean()) if len(G) else None
    iso_fail_loose = float(((G[:, 2] + G[:, 1]) < need).mean()) if len(G) else None
    res[ad] = dict(structures=int(len(a)), top_libs=libs, truth_has_aliphOH_or_COOH=float(ok_strict.mean()) if len(a) else None,
                   truth_has_anyOH_or_COOH=float(ok_loose.mean()) if len(a) else None, isomers_checked=int(len(G)),
                   isomers_lacking_aliphOH_or_COOH=iso_fail_strict, isomers_lacking_anyOH_or_COOH=iso_fail_loose)
    print(ad, res[ad], flush=True)
res['secs'] = round(time.time() - t0, 1)
json.dump(res, open(OUT, 'w'), indent=1, default=str)
print('done', res['secs'])
