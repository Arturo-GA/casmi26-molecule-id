"""Transductive 'propagate to spectral neighbours' on Codex's R10b panel, with the REAL final lists of the public 0.501 base.

Read-only. For each molecule X: neighbours Y = other panel molecules whose neutral mass differs from X's by one common
natural-product edit (O, CH2, CH2O, hexose, deoxyhexose, pentose, acetyl, H2; either sign) and whose merged spectrum has a
modified cosine >= CMIN with X's (same polarity). The parent is Y's LEADER in the base list (not its true structure);
ONE edit of the parent, kept if its mass equals X's neutral mass (from precursor m/z and adduct) within 10 ppm and it is
not already in X's list. The candidates are scored by Tanimoto with X's predicted MIST (M050) fingerprint (K most
probable bits for the candidate's formula), and the best one is inserted at rank 2 if it passes the gate TAU.
Paired MRR change against the base, overall, natural-product stratum and inside the weak group (library_max < 0.825,
external library did not change the leader, all spectra positive). Also the oracle variant (parent = Y's true structure)
to separate enumeration coverage from neighbour-identification errors.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdChemReactions
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
ROOT = Path('C:/Kaggle/CASMI 2026')
RP = ROOT / 'experiments' / 'r10b_external_np_0501'
O = RP / 'outputs' / 'raw0501_runpod_l40s_fp16_empty_pool_v2'
GI = ROOT / 'experiments' / 'gen_insert_20261123'
MF = ROOT / 'experiments' / 'mist_ft_20261123'
RNG = np.random.default_rng(20261124)

lab = pd.DataFrame(json.load(open(RP / 'panel' / 'labels' / 'all_labels.json', encoding='utf-8'))).set_index('molecule_id')
L = pd.read_parquet(GI / 'private' / 'lists_R.parquet').sort_values(['molecule_id', 'pos'])
lists = {m: g for m, g in L.groupby('molecule_id')}
mols = sorted(lists)
tp = {m: (int(g.pos[g.is_true].iloc[0]) if g.is_true.any() else None) for m, g in lists.items()}
q = pd.read_parquet(RP / 'panel' / 'inference' / 'queries.parquet')
AD = {'[M+H]+': 1.007276, '[M+NH4]+': 18.033823, '[M+Na]+': 22.989218, '[M-H]-': -1.007276}
q = q[q.adduct.isin(AD)]
q['neutral'] = q.precursor_mz - q.adduct.map(AD)
neutral = q.groupby('molecule_id').neutral.median().to_dict()

# weak group, as in experiments/gen_insert_20261123/check_cell_stratum.py
ev = pd.read_parquet(O / 'final_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
lm = ev.groupby('molecule_id').library_max.max().to_dict()
sub = pd.read_csv(O / 'submission.csv', dtype=str, keep_default_na=False)
pre = dict(pd.read_csv(O / 'submission_pre_apex_extlib.csv', dtype=str, keep_default_na=False).values)
pos_all = q.assign(p=q.adduct.str.endswith('+')).groupby('molecule_id').p.all().to_dict()
weak = {m for m, s in zip(sub.molecule_id, sub.smiles) if (not lm.get(m, 0.0) >= 0.825) and pre.get(m, s).split(';')[0] == s.split(';')[0] and bool(pos_all.get(m, False))}
is_np = {m: lab.loc[m, 'np_status'] == 'natural_product' for m in mols}
print('lists', len(mols), '| weak group', len(weak), '| natural products', sum(is_np.values()), '| answer absent', sum(tp[m] is None for m in mols))


def merged(g):
    out = {}
    for pol, gg in g.groupby(g.adduct.str.endswith('+')):
        mz = np.concatenate([np.asarray(x, float) for x in gg.ms2_mzs])
        it = np.concatenate([np.asarray(x, float) for x in gg.ms2_normalized_intensities])
        if len(mz) == 0:
            continue
        df = pd.DataFrame({'b': np.round(mz, 2), 'mz': mz, 'i': np.sqrt(np.clip(it, 0, None))}).sort_values('i', ascending=False).drop_duplicates('b').head(150)
        out[bool(pol)] = (df.mz.values, df.i.values / np.linalg.norm(df.i.values), float(gg.precursor_mz.median()))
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


spec = {m: merged(g) for m, g in q.groupby('molecule_id')}
DELTAS = [15.994915, 14.015650, 30.010565, 162.052824, 146.057909, 132.042259, 42.010565, 2.015650]
ms = np.array([neutral.get(m, np.nan) for m in mols])
pairs = {}
for i, mx in enumerate(mols):
    if np.isnan(ms[i]):
        continue
    d = ms[i] - ms
    ok = np.zeros(len(mols), bool)
    for dl in DELTAS:
        ok |= np.abs(np.abs(d) - dl) <= 0.003 + ms[i] * 1e-5
    ok[i] = False
    for j in np.nonzero(ok)[0]:
        a, b = spec.get(mx, {}), spec.get(mols[j], {})
        c = max([mod_cos(a[p], b[p]) for p in a if p in b] or [0.0])
        pairs.setdefault(mx, []).append((c, mols[j]))
print('molecules with a mass-compatible partner', len(pairs), '| pairs', sum(len(v) for v in pairs.values()))

HEX, DHEX, PEN = 'C1OC(CO)C(O)C(O)C1O', 'C1OC(C)C(O)C(O)C1O', 'C1OCC(O)C(O)C1O'
SM = {
    'hydroxylation_ar': '[cH:1]>>[c:1]O', 'hydroxylation_al': '[CX4;!H0:1]>>[C:1]O', 'O_methylation': '[OX2H1:1]>>[O:1]C',
    'N_methylation': '[NX3;H1,H2;!$(NC=O):1]>>[N:1]C', 'methoxylation_ar': '[cH:1]>>[c:1]OC', 'O_hexosylation': f'[OX2H1:1]>>[O:1]{HEX}',
    'O_deoxyhexosylation': f'[OX2H1:1]>>[O:1]{DHEX}', 'O_pentosylation': f'[OX2H1:1]>>[O:1]{PEN}', 'O_acetylation': '[OX2H1:1]>>[O:1]C(C)=O',
    'hydrogenation': '[C:1]=[C:2]>>[C:1][C:2]', 'dehydroxylation_ar': '[c:1]-[OX2H1]>>[c:1]', 'dehydroxylation_al': '[CX4:1]-[OX2H1]>>[C:1]',
    'O_demethylation': '[O:1]-[CH3]>>[O:1]', 'N_demethylation': '[N:1]-[CH3]>>[N:1]', 'demethoxylation_ar': '[c:1]-[OX2]-[CH3]>>[c:1]',
    'O_dehexosylation': '[O:1]-[CH1]1-[O]-[CH1](-[CH2]-[OH])-[CH1](-[OH])-[CH1](-[OH])-[CH1]1-[OH]>>[O:1]',
    'O_dedeoxyhexosylation': '[O:1]-[CH1]1-[O]-[CH1](-[CH3])-[CH1](-[OH])-[CH1](-[OH])-[CH1]1-[OH]>>[O:1]',
    'O_depentosylation': '[O:1]-[CH1]1-[O]-[CH2]-[CH1](-[OH])-[CH1](-[OH])-[CH1]1-[OH]>>[O:1]', 'O_deacetylation': '[O:1]-C(=O)-[CH3]>>[O:1]',
}
RX = {k: rdChemReactions.ReactionFromSmarts(v) for k, v in SM.items()}
for r in RX.values():
    r.Initialize()
_E = {}


def edits(s):
    if s in _E:
        return _E[s]
    m = Chem.MolFromSmiles(s)
    out = {}
    if m is not None:
        for name, r in RX.items():
            try:
                prods = r.RunReactants((m,), maxProducts=400)
            except Exception:
                continue
            for p in prods:
                x = p[0]
                try:
                    Chem.SanitizeMol(x)
                    ik = Chem.MolToInchiKey(x)[:14]
                    if ik and ik not in out:
                        out[ik] = (name, Descriptors.ExactMolWt(x), Chem.MolToSmiles(x), CalcMolFormula(x))
                except Exception:
                    pass
    _E[s] = out
    return out


z = np.load(MF / 'results' / 'fp' / 'fp_R_M050.npz')
fpos = {(m, t): i for i, (m, t) in enumerate(zip(z['molecule_id'], z['tag'])) if z['ok'][i]}
P = z['p_spec']


def pred_bits(m, f):
    i = fpos.get((m, f))
    if i is None:
        return None
    p = P[i].astype(np.float32)
    k = max(int(np.rint(float(p.sum()))), 1)
    return set(int(b) for b in np.argsort(-p, kind='stable')[:k])


def tanimoto(bits, smi):
    m = Chem.MolFromSmiles(smi)
    on = set(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=4096).GetOnBits())
    return len(on & bits) / max(len(on | bits), 1)


F1 = pd.read_parquet(GI / 'private' / 'formulas_R.parquet').set_index('molecule_id').F1.to_dict()


def proposals(cmin, oracle=False, topn=3):
    out = {}
    for mx in mols:
        nb = sorted([p for p in pairs.get(mx, []) if p[0] >= cmin], reverse=True)[:topn]
        if not nb:
            continue
        inl = set(lists[mx].ik14)
        cands = {}
        for c, my in nb:
            parent = lab.loc[my, 'smiles'] if oracle else lists[my].smiles.iloc[0]
            for ik, (name, mw, smi, f) in edits(parent).items():
                if ik in inl or abs(mw - neutral[mx]) > neutral[mx] * 1e-5:
                    continue
                if ik not in cands:
                    cands[ik] = (c, name, smi, f)
        if not cands:
            continue
        best = None
        for ik, (c, name, smi, f) in cands.items():
            bits = pred_bits(mx, f) or pred_bits(mx, F1.get(mx))
            s = tanimoto(bits, smi) if bits else 0.0
            if best is None or s > best[0]:
                best = (s, ik, name, c, len(cands))
        out[mx] = best
    return out


def rr(t):
    return 0.0 if t is None else 1.0 / (t + 1)


def after(m, ins_ik):
    t = tp[m]
    if ins_ik == lab.loc[m, 'key']:
        return 0.5
    if t is None:
        return 0.0
    if t == 0:
        return 1.0
    return 1.0 / (t + 2) if t + 1 < 25 else 0.0


def ci(x):
    x = np.asarray(x, float)
    b = x[RNG.integers(0, len(x), (4000, len(x)))].mean(1)
    return [round(float(np.quantile(b, 0.025)), 5), round(float(np.quantile(b, 0.975)), 5)]


res = {}
for oracle in (False, True):
    for cmin in (0.5, 0.7):
        pr = proposals(cmin, oracle)
        for tau in (0.0, 0.4, 0.5, 0.6, 0.7):
            for scope in ('all', 'weak'):
                d = []
                ins = hits = 0
                for m in mols:
                    b = pr.get(m)
                    act = b is not None and b[0] >= tau and (scope == 'all' or m in weak)
                    if act:
                        ins += 1
                        hits += b[1] == lab.loc[m, 'key']
                    d.append((after(m, b[1]) if act else rr(tp[m])) - rr(tp[m]))
                d = np.array(d)
                npm = np.array([is_np[m] for m in mols])
                k = f"{'oracle' if oracle else 'leaders'} cmin{cmin} tau{tau} {scope}"
                res[k] = dict(inserted=ins, hits=hits, delta=round(float(d.mean()), 5), ci=ci(d), np_delta=round(float(d[npm].mean()), 5), np_ci=ci(d[npm]),
                              up=int((d > 1e-9).sum()), down=int((d < -1e-9).sum()))
                print(k, res[k], flush=True)
        if not oracle:
            nb_edit = Counter(v[2] for v in pr.values())
            print('  edit of the chosen candidates (no gate):', dict(nb_edit.most_common(8)))
json.dump(res, open(Path(__file__).with_suffix('.json'), 'w'), indent=1)
