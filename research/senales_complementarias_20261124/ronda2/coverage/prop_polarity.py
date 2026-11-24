"""Ceiling of a transductive 'propagate to spectral neighbours' signal on the organizer's 250 NP examples (read-only).

For each molecule X: take its top-K spectral neighbours Y inside the same set (modified cosine of merged spectra, same
polarity), apply ONE common natural-product edit to Y's TRUE structure (oracle identification of Y), keep the products
whose monoisotopic mass equals X's within 10 ppm, and check whether X's true structure (InChIKey first block) is among them.
Edits, forward and reverse: hydroxylation (aromatic / aliphatic C-H), O-/N-methylation, aromatic methoxylation,
O-hexosylation, O-deoxyhexosylation, O-pentosylation, O-acetylation, C=C hydrogenation (forward only).
Prints the hit rate, the size of the mass-filtered candidate set, and the same with the neighbour's identity restricted
to cosine >= 0.7 (a proxy for 'confident neighbour').
"""
import sys
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdChemReactions

RDLogger.DisableLog('rdApp.*')
SRC, K = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3
cols = ['inchikey14', 'normalized_smiles', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
t = pq.read_table(SRC, columns=cols, filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
mols = t.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles']].reset_index(drop=True)
keys = list(mols.inchikey14)
smi = dict(zip(mols.inchikey14, mols.normalized_smiles))
mass = {k: Descriptors.ExactMolWt(Chem.MolFromSmiles(s)) for k, s in smi.items()}
n = len(keys)

HEX = 'C1OC(CO)C(O)C(O)C1O'
DHEX = 'C1OC(C)C(O)C(O)C1O'
PEN = 'C1OCC(O)C(O)C1O'
FWD = {
    'hydroxylation_ar': '[cH:1]>>[c:1]O',
    'hydroxylation_al': '[CX4;!H0:1]>>[C:1]O',
    'O_methylation': '[OX2H1:1]>>[O:1]C',
    'N_methylation': '[NX3;H1,H2;!$(NC=O):1]>>[N:1]C',
    'methoxylation_ar': '[cH:1]>>[c:1]OC',
    'O_hexosylation': f'[OX2H1:1]>>[O:1]{HEX}',
    'O_deoxyhexosylation': f'[OX2H1:1]>>[O:1]{DHEX}',
    'O_pentosylation': f'[OX2H1:1]>>[O:1]{PEN}',
    'O_acetylation': '[OX2H1:1]>>[O:1]C(C)=O',
    'hydrogenation': '[C:1]=[C:2]>>[C:1][C:2]',
}
REV = {
    'dehydroxylation_ar': '[c:1]-[OX2H1]>>[c:1]',
    'dehydroxylation_al': '[CX4:1]-[OX2H1]>>[C:1]',
    'O_demethylation': '[O:1]-[CH3]>>[O:1]',
    'N_demethylation': '[N:1]-[CH3]>>[N:1]',
    'demethoxylation_ar': '[c:1]-[OX2]-[CH3]>>[c:1]',
    'O_dehexosylation': '[O:1]-[CH1]1-[O]-[CH1](-[CH2]-[OH])-[CH1](-[OH])-[CH1](-[OH])-[CH1]1-[OH]>>[O:1]',
    'O_dedeoxyhexosylation': '[O:1]-[CH1]1-[O]-[CH1](-[CH3])-[CH1](-[OH])-[CH1](-[OH])-[CH1]1-[OH]>>[O:1]',
    'O_depentosylation': '[O:1]-[CH1]1-[O]-[CH2]-[CH1](-[OH])-[CH1](-[OH])-[CH1]1-[OH]>>[O:1]',
    'O_deacetylation': '[O:1]-C(=O)-[CH3]>>[O:1]',
}
RX = {k: rdChemReactions.ReactionFromSmarts(v) for k, v in {**FWD, **REV}.items()}
for r in RX.values():
    r.Initialize()


def edits(s):
    m = Chem.MolFromSmiles(s)
    out = {}
    for name, r in RX.items():
        try:
            prods = r.RunReactants((m,), maxProducts=400)
        except Exception:
            continue
        for p in prods:
            q = p[0]
            try:
                Chem.SanitizeMol(q)
                ik = Chem.MolToInchiKey(q)[:14]
                if ik and ik not in out:
                    out[ik] = (name, Descriptors.ExactMolWt(q))
            except Exception:
                pass
    return out


def merged(g):
    out = {}
    for pol, gg in g.groupby('ionization_mode'):
        mz = np.concatenate([np.asarray(x, float) for x in gg.ms2_mzs])
        it = np.concatenate([np.asarray(x, float) for x in gg.ms2_normalized_intensities])
        if len(mz) == 0:
            continue
        df = pd.DataFrame({'b': np.round(mz, 2), 'mz': mz, 'i': np.sqrt(np.clip(it, 0, None))}).sort_values('i', ascending=False).drop_duplicates('b').head(150)
        out[pol] = (df.mz.values, df.i.values / np.linalg.norm(df.i.values), float(gg.precursor_mz.median()))
    return out


def mod_cos(A, B, tol=0.01):
    mza, ia, pa = A
    mzb, ib, pb = B
    shift = pa - pb
    cand = []
    for s in ((0.0, shift) if abs(shift) > tol else (0.0,)):
        d = np.abs(mza[:, None] - (mzb[None, :] + s))
        ii, jj = np.nonzero(d <= tol)
        cand += [(ia[x] * ib[y], x, y) for x, y in zip(ii, jj)]
    cand.sort(reverse=True)
    ua, ub, tot = set(), set(), 0.0
    for v, x, y in cand:
        if x in ua or y in ub:
            continue
        ua.add(x); ub.add(y); tot += v
    return tot


spec = {k: merged(g) for k, g in t.groupby('inchikey14')}
S = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1, n):
        a, b = spec.get(keys[i], {}), spec.get(keys[j], {})
        S[i, j] = S[j, i] = max([mod_cos(a[p], b[p]) for p in a if p in b] or [0.0])
np.fill_diagonal(S, -1)

E = {k: edits(smi[k]) for k in keys}
hits, hits_conf, sizes, by_edit, conf_n = 0, 0, [], Counter(), 0
HITSET = set()
any_pair_hit = 0
for i, kx in enumerate(keys):
    nb = np.argsort(-S[i])[:K]
    cands = {}
    conf = False
    hit_conf = False
    for j in nb:
        ky = keys[j]
        for ik, (name, mw) in E[ky].items():
            if abs(mw - mass[kx]) <= mass[kx] * 1e-5:
                cands.setdefault(ik, name)
        if S[i, j] >= 0.7:
            conf = True
            if kx in {ik for ik, (nm, mw) in E[ky].items()}:
                hit_conf = True
    sizes.append(len(cands))
    if kx in cands:
        HITSET.add(kx)
        hits += 1
        by_edit[cands[kx]] += 1
    conf_n += conf
    hits_conf += hit_conf
    # upper bound over ALL other molecules (not only spectral neighbours)
    if any(kx in E[ky] for ky in keys if ky != kx):
        any_pair_hit += 1
POL = {k: ("pos_only" if set(g.ionization_mode)=={"positive"} else ("neg_only" if set(g.ionization_mode)=={"negative"} else "both")) for k, g in t.groupby("inchikey14")}
print("hit polarity mix:", Counter(POL[k] for k in HITSET))
confhit = [keys[i] for i in range(n) if keys[i] in HITSET and S[i, np.argsort(-S[i])[:K]].max() >= 0.7]
print("hits whose best top-K neighbour has cosine>=0.7:", len(confhit), Counter(POL[k] for k in confhit))
import json; json.dump({"hits": sorted(HITSET), "pol": {k: POL[k] for k in HITSET}}, open(sys.argv[3], "w"))
sizes = np.array(sizes); hit_mask = np.array([keys[i] in HITSET for i in range(n)])
print(f'molecules {n}; neighbours per molecule K={K}')
print(f'true structure = one edit of a top-{K} spectral neighbour (mass-filtered 10 ppm): {hits} of {n} ({hits / n:.1%})')
print(f'  by edit: {dict(by_edit.most_common())}')
print(f'  candidate set size after the mass filter: median {np.median(sizes):.0f}, mean {sizes.mean():.1f}, p90 {np.percentile(sizes, 90):.0f}, empty {int((sizes == 0).sum())}')
print(f'  among hits, candidate set size median {np.median(sizes[[keys[i] in set() for i in range(n)]] if False else sizes):.0f}')
print(f'molecules with a neighbour at cosine >= 0.7: {conf_n}; true structure = one edit of such a neighbour: {hits_conf}')
print(f'upper bound, one edit of ANY other molecule of the set: {any_pair_hit} of {n} ({any_pair_hit / n:.1%})')
print('hit-set sizes (candidates after the mass filter, molecules where the answer is in the set):', sorted(sizes[hit_mask].tolist()))
nonempty = sizes > 0
print('non-empty sets:', int(nonempty.sum()), '| answer inside:', int(hit_mask.sum()), '| total candidates proposed:', int(sizes.sum()))
