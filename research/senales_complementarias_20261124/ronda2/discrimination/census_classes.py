"""Read-only census for the discrimination ideator (CPU, one thread).
1) Negative-mode NP diagnostic classes in train: flavonoid O-/C-glycosides, acyl-quinic acids, sulfates, glucuronides.
   Counts structures, negative spectra outside enveda-180, and same-formula isomer groups inside each class
   (the bench a training-free positional rule would be scored on).
2) One-edit same-scaffold pairs among LOTUS-annotated train structures (+O, +CH2, +CH2O, +C2H2O): the bench for
   shifted-fragment site localisation (parent spectrum -> child site).
Writes census_classes.json next to this script. No project file is modified."""
import json, os, sys, time
from collections import Counter, defaultdict
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*')

ROOT = r'C:/Kaggle/CASMI 2026'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'census_classes.json')
t0 = time.time()
cols = ['ingest_lib', 'normalized_smiles', 'inchikey14', 'molecular_formula', 'ionization_mode', 'instrument_type', 'adduct']
t = pd.read_parquet(os.path.join(ROOT, 'data/train.parquet'), columns=cols)
t['neg'] = t.ionization_mode.astype(str).str.lower().str.startswith('neg')
t['e180'] = t.ingest_lib == 'enveda-180'
t['npx'] = t.ingest_lib == 'enveda-np-examples'
print('read', len(t), f'{time.time()-t0:.0f}s', flush=True)
g = t.groupby('inchikey14', sort=False)
S = g.agg(smiles=('normalized_smiles', 'first'), formula=('molecular_formula', 'first'), n=('neg', 'size'))
S['nneg_ext'] = t[t.neg & ~t.e180].groupby('inchikey14').size().reindex(S.index).fillna(0).astype(int)
S['nneg_npx'] = t[t.neg & t.npx].groupby('inchikey14').size().reindex(S.index).fillna(0).astype(int)
S['is_npx'] = S.index.isin(set(t.loc[t.npx, 'inchikey14']))
S['only_e180'] = ~S.index.isin(set(t.loc[~t.e180, 'inchikey14']))
print('structures', len(S), f'{time.time()-t0:.0f}s', flush=True)

P = {
    # chromen-4-one with an aryl on C2 or C3 (flavones, flavonols, flavanones, isoflavones)
    'flavonoid': '[#6]1~[#6]~[#6](=[#8])~[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~2~[#8]~1',
    'aryl_on_ring': '[#6;R1]1(-[c]2[c][c][c][c][c]2)~[#6]~[#6](=[#8])~[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~2~[#8]~1',
    'aryl_on_c3': '[#6;R1]1~[#6;R1](-[c]2[c][c][c][c][c]2)~[#6](=[#8])~[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~2~[#8]~1',
    'o_glyc': '[#6]-[OX2;!R]-[CX4;R1]1-[OX2;R1]-[CX4;R1]-[CX4;R1]-[CX4;R1]-[CX4;R1]-1',
    'o_glyc5': '[#6]-[OX2;!R]-[CX4;R1]1-[OX2;R1]-[CX4;R1]-[CX4;R1]-[CX4;R1]-1',
    'c_glyc': '[c]-[CX4;R1]1-[OX2;R1]-[CX4;R1]-[CX4;R1](-[OX2H1])-[CX4;R1](-[OX2H1])-[CX4;R1]-1',
    'quinic': '[#6]1(-[#8])-[#6]-[#6](-[#8])(-[#6](=[#8])-[#8])-[#6]-[#6](-[#8])-[#6]-1-[#8]',
    'cinnamoyl_ester': '[#8;!H1]-[#6](=[#8])-[#6]=[#6]-c1ccccc1',
    'sulfate': '[#6]-[#8]-[SX4](=[OX1])(=[OX1])-[OX2H1,OX1-]',
    'glucuronide': '[#6]-[OX2]-[CX4;R1]1-[OX2;R1]-[CX4;R1](-[CX3](=[OX1])-[OX2H1,OX1-])-[CX4;R1]-[CX4;R1]-[CX4;R1]-1',
}
Q = {k: Chem.MolFromSmarts(v) for k, v in P.items()}
assert all(q is not None for q in Q.values()), [k for k, q in Q.items() if q is None]
flags = {k: np.zeros(len(S), bool) for k in P}
scaf = np.empty(len(S), object); elem = {}
lotus = set(pd.read_parquet(os.path.join(ROOT, 'research/external/np_knowledge_table/lotus_structure_genus.parquet'), columns=['ik14']).ik14)
S['lotus'] = S.index.isin(lotus)
for i, smi in enumerate(S.smiles.values):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        continue
    for k, q in Q.items():
        flags[k][i] = m.HasSubstructMatch(q)
    if S.lotus.values[i]:
        try:
            scaf[i] = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        except Exception:
            scaf[i] = None
    if (i + 1) % 50000 == 0:
        print(' parsed', i + 1, f'{time.time()-t0:.0f}s', flush=True)
for k in P:
    S[k] = flags[k]
S['flav_oglyc'] = S.flavonoid & (S.o_glyc | S.o_glyc5)
S['flav_cglyc'] = S.flavonoid & S.c_glyc
S['acylquinic'] = S.quinic & S.cinnamoyl_ester
res = {'n_structures': int(len(S)), 'n_lotus_structures': int(S.lotus.sum())}
for cls in ['flavonoid', 'flav_oglyc', 'flav_cglyc', 'acylquinic', 'sulfate', 'glucuronide', 'o_glyc']:
    d = S[S[cls] & ~S.only_e180]
    grp = d[d.nneg_ext > 0].groupby('formula').size()
    multi = grp[grp >= 2]
    res[cls] = dict(structures_non_e180=int(len(d)), with_neg_spectra_non_e180=int((d.nneg_ext > 0).sum()),
                    neg_spectra_non_e180=int(d.nneg_ext.sum()), np_examples=int(d.is_npx.sum()),
                    np_examples_with_neg=int((d.nneg_npx > 0).sum()),
                    same_formula_groups_ge2_with_neg=int(len(multi)), structures_in_those_groups=int(multi.sum()))
    print(cls, res[cls], flush=True)
# 2) one-edit same-scaffold pairs among LOTUS-annotated train structures
EL = ['C', 'H', 'N', 'O', 'S', 'P', 'Cl', 'Br', 'F', 'I']
import re
def fvec(f):
    v = np.zeros(len(EL), np.int16)
    for e, c in re.findall(r'([A-Z][a-z]?)(\d*)', f or ''):
        if e in EL:
            v[EL.index(e)] += int(c) if c else 1
        elif e:
            return None
    return v
EDITS = {'O': [0, 0, 0, 1], 'CH2': [1, 2, 0, 0], 'CH2O': [1, 2, 0, 1], 'C2H2O': [2, 2, 0, 1]}
EV = {k: np.array(v + [0] * (len(EL) - 4), np.int16) for k, v in EDITS.items()}
L = S[S.lotus & ~S.only_e180].copy(); L['scaf'] = scaf[np.flatnonzero((S.lotus & ~S.only_e180).values)]
L = L[L.scaf.notna() & (L.scaf != '')]
pairs = Counter(); kids = defaultdict(set); kid_npx = defaultdict(set); groups_used = 0
for sc, d in L.groupby('scaf', sort=False):
    if len(d) < 2 or len(d) > 400:
        continue
    V = [fvec(f) for f in d.formula.values]
    ok = [i for i, v in enumerate(V) if v is not None]
    if len(ok) < 2:
        continue
    M = np.stack([V[i] for i in ok]); keys = d.index.values[ok]; npxf = d.is_npx.values[ok]
    D = M[:, None, :] - M[None, :, :]
    hit_any = False
    for k, ev in EV.items():
        ii, jj = np.nonzero((D == ev).all(-1))   # child ii = parent jj + edit
        if len(ii):
            hit_any = True
            pairs[k] += len(ii)
            for a, b in zip(ii, jj):
                kids[k].add(keys[a])
                if npxf[a]:
                    kid_npx[k].add(keys[a])
    groups_used += hit_any
res['one_edit_same_scaffold'] = {k: dict(pairs=int(pairs[k]), distinct_children=len(kids[k]), children_in_np_examples=len(kid_npx[k])) for k in EV}
res['one_edit_scaffold_groups_with_pairs'] = int(groups_used)
res['secs'] = round(time.time() - t0, 1)
print(json.dumps(res['one_edit_same_scaffold']), flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
print('done', res['secs'], 's')
