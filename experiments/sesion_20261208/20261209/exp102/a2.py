"""EXP102 A-2: audit Codex's candidate cell on OUR B, and separate its two ingredients.

Codex reports +0.00207 on the 607 panel, but his baseline is not what we submit: in complementos.py the
base score is `parent + 0.3*doc`, the documentation/popularity-reranked B30 family. The cell we would
actually ship does TWO things at once (notebook, last cell):

    score = -log(rank) + 0.3 * z(popularity)      <- reranks EVERY non-VT slot, rank 1 included
    then, within each formula subgroup, add ln(2) * fragment evidence

So its head changes can come from popularity rather than from fragments. This measures, on OUR B lists
(w_nostrat/submission_arm1.csv = the content of submission 59681180) and on the 357 leakage-free
molecules:

    (a) the full cell            = popularity + fragments
    (b) fragments only           = -log(rank) + fragments, no popularity
    (p) popularity only          = -log(rank) + popularity, no fragments

with heads changed / won / lost and a paired bootstrap over molecules. The functions below are faithful
copies of the candidate cell's, so this measures Codex's rule and not my paraphrase of it.
"""
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402  (p7.mk = the official metric key, p7.LAB = labels607)

W = ROOT / 'exp100/out/w_nostrat'
POP = Path(r'C:\casmi_data\datasets\dmitriigluzdov\casmi26-pubchem-popularity-prior')
H, PROTON = 1.00782503223, 1.00727646662
SIGN = {'[M+H]+': 1, '[M-H]-': -1}


# ---------------------------------------------------------------- candidate cell, copied verbatim
@lru_cache(None)
def raw(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(m)[:14]


@lru_cache(maxsize=30000)
def cleavages(smiles):
    mol = Chem.MolFromSmiles(smiles)
    empty = np.empty((0, 2))
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return empty
    table = Chem.GetPeriodicTable()
    atoms = list(mol.GetAtoms())
    if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() or a.GetIsotope() for a in atoms):
        return empty
    mass = np.array([table.GetMostCommonIsotopeMass(a.GetAtomicNum()) + H * a.GetTotalNumHs() for a in atoms])
    total = mass.sum()
    if not np.isclose(total, Descriptors.ExactMolWt(mol), atol=2e-5, rtol=0):
        return empty
    parent, order = {0: -1}, [0]
    for node in order:
        for adj in atoms[node].GetNeighbors():
            idx = adj.GetIdx()
            if idx not in parent:
                parent[idx] = node
                order.append(idx)
    result = set()
    for node in reversed(order[1:]):
        other = parent[node]
        bond = mol.GetBondBetweenAtoms(node, other)
        if bond.GetBondType() == Chem.BondType.SINGLE and not bond.IsInRing():
            for shift in (-H, H):
                first = mass[node] + shift
                left, right = sorted((first, total - first))
                if left >= 35 and right - left > .03:
                    result.add((round(left, 6), round(right, 6)))
        mass[other] += mass[node]
    return np.asarray(sorted(result)).reshape(-1, 2)


def prepare(rows):
    scans = []
    for r in rows.itertuples():
        if r.adduct not in SIGN:
            continue
        sign = SIGN[r.adduct]
        mz, signal = np.asarray(r.ms2_mzs), np.asarray(r.ms2_normalized_intensities)
        valid = np.isfinite(mz) & np.isfinite(signal) & (signal > 0) & (mz > 32) & (mz < r.precursor_mz - 4)
        if not valid.any():
            continue
        mz, signal = mz[valid], signal[valid]
        signal = signal / signal.max()
        idx = np.flatnonzero(signal >= .015)
        idx = idx[np.argsort(signal[idx], kind='stable')[-100:]]
        idx = idx[np.argsort(mz[idx])]
        scans.append((sign, mz[idx] - sign * PROTON, signal[idx]))
    return scans


@lru_cache(None)
def formula(s):
    m = Chem.MolFromSmiles(s)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else '?'


def matches(masses, mz):
    if not len(masses):
        return np.zeros(len(mz), dtype=bool)
    masses = np.unique(masses)
    pos = np.searchsorted(masses, mz)
    nearest = np.minimum(abs(masses[np.maximum(0, pos - 1)] - mz), abs(masses[np.minimum(pos, len(masses) - 1)] - mz))
    return nearest <= np.maximum(.004, 15e-6 * mz)


def score_group(smiles, scans):
    n = len(smiles)
    fragments = [cleavages(s).flatten() for s in smiles]
    scores = np.zeros((n, 3))
    for _, mz, signal in scans:
        hit = np.array([matches(m, mz) for m in fragments])
        freq = hit.sum(axis=0)
        rarity = np.log((n + .5) / (freq + .5))
        intens = np.sqrt(signal)
        diagnostic = hit @ (rarity * intens)
        shared = hit @ intens
        displaced = np.array([matches(m, mz + .37) for m in fragments])
        decoy = displaced @ (np.log((n + .5) / (displaced.sum(0) + .5)) * intens)
        scores = np.maximum(scores, np.column_stack([diagnostic, shared, decoy]))
    return 1 - np.exp(-scores)


def norm(values):
    v = np.asarray(values, float)
    known = np.isfinite(v)
    if known.sum() < 2:
        return np.zeros(len(v))
    v = np.where(known, v, np.nanmin(v))
    return (v - v.mean()) / max(v.std(), 1e-9)


def chemical_order(row, metric, score, positions, scans, use_fragments=True):
    perm = np.arange(len(row))
    perm[positions] = positions[np.argsort(-score[positions], kind='stable')]
    if use_fragments and scans:
        groups = defaultdict(list)
        for slot in positions:
            groups[formula(row[perm[slot]])].append(slot)
        for slots in groups.values():
            if len(slots) < 2:
                continue
            indices = perm[slots]
            unique = {}
            for idx in indices:
                unique.setdefault(metric(row[idx]), row[idx])
            if len(unique) < 2:
                continue
            evidence = score_group(list(unique.values()), scans)[:, 1]
            per_key = dict(zip(unique, evidence))
            new = score[indices] + np.log(2) * np.array([per_key[metric(row[i])] for i in indices])
            perm[slots] = indices[np.argsort(-new, kind='stable')]
    return [row[i] for i in perm]


# ---------------------------------------------------------------- measurement
def main():
    lists = pd.read_csv(W / 'submission_arm1.csv', keep_default_na=False, dtype=str)
    rows = {m: s.split(';') for m, s in lists.itertuples(index=False, name=None)}
    vt = json.loads((W / 'vt_lists.json').read_text())
    lab = p7.LAB
    obs = pd.read_parquet(W / 'effective_query_spectra.parquet',
                          columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    scans = {m: prepare(g) for m, g in obs.groupby('molecule_id')}

    allsm = {s for r in rows.values() for s in r}
    ik = {s: raw(s) for s in allsm}
    pop_tab = pd.read_csv(POP / 'pool_popularity.csv', usecols=['inchikey14', 'pop']).groupby('inchikey14')['pop'].max()
    pop = pop_tab.to_dict()
    mkey = {s: p7.mk(s) for s in allsm}
    print(f'{len(rows)} lists | {len(allsm)} distinct SMILES | '
          f'popularity known for {sum(1 for s in allsm if pop.get(ik[s]) is not None)}')

    variants = {'a_full': dict(poparg=.3, frag=True), 'b_frag': dict(poparg=0., frag=True),
                'p_pop': dict(poparg=.3, frag=False)}
    out = {}
    for name, cfg in variants.items():
        res = {}
        for m, row in rows.items():
            if m not in vt or m not in scans:
                res[m] = row
                continue
            blocked = set(vt[m]['keys'][:50])
            positions = np.array([j for j, s in enumerate(row) if mkey[s] not in blocked], dtype=int)
            if not len(positions):
                res[m] = row
                continue
            score = -np.log(np.arange(1, len(row) + 1))
            if cfg['poparg']:
                score = score + cfg['poparg'] * norm([pop.get(ik[s], np.nan) for s in row])
            res[m] = chemical_order(row, lambda s: mkey[s], score, positions, scans[m], cfg['frag'])
        out[name] = res
        print(f'  {name}: built')

    def rr(order, m):
        t = lab[m][0]
        ks = [mkey[s] for s in order]
        return 1 / (ks.index(t) + 1) if t in ks else 0.

    clean = [m for m in rows if lab[m][1] != 'np250']
    print(f'\nclean molecules (no train leakage): {len(clean)}')
    rng = np.random.default_rng(20261212)
    base = {m: rr(rows[m], m) for m in rows}
    print(f'B baseline MRR: 607 {np.mean([base[m] for m in rows]):.5f} | '
          f'clean {np.mean([base[m] for m in clean]):.5f}')
    print(f"\n{'variant':8s} {'MRR clean':>10s} {'dMRR':>10s} {'95% CI':>22s} {'heads':>6s} {'won':>4s} {'lost':>5s}")
    for name, res in out.items():
        for label, ids in (('clean', clean), ('607', list(rows))):
            d = np.array([rr(res[m], m) - base[m] for m in ids])
            heads = sum(1 for m in ids if res[m][0] != rows[m][0])
            won = sum(1 for m in ids if rr(res[m], m) == 1 and base[m] != 1)
            lost = sum(1 for m in ids if rr(res[m], m) != 1 and base[m] == 1)
            boots = rng.choice(d, (5000, len(d))).mean(1)
            mrr = np.mean([rr(res[m], m) for m in ids])
            print(f'{name:8s} {label:5s} {mrr:9.5f} {d.mean():+10.5f} '
                  f'[{np.quantile(boots, .025):+.5f},{np.quantile(boots, .975):+.5f}] '
                  f'{heads:6d} {won:4d} {lost:5d}')


if __name__ == '__main__':
    main()
