"""EXP102 Z-3: differential fragment evidence - only the masses EXCLUSIVE to one of two same-formula rivals.

This is the right follow-up to Z-1, whose failure was mechanical: 7 of 10 rescuable queries tied to every
decimal because same-formula isomers share nearly all their fragment masses. Z-3 throws the shared
masses away and scores only what distinguishes them.

From the spec: 2-cut fragmentation, window 60 <= m/z <= precursor - 5, peak weight
intensity**0.59 * exp(-cost/150), no MetFrag mass weight. The spec's "cost" units are not in the note, so
cost = 100 * (number of bonds broken to reach that fragment) - cheaper fragments weigh more, 1 cut = 0.51
and 2 cuts = 0.26. That choice is stated rather than hidden; the sign of the comparison is what the
criterion tests, and it is unchanged by any monotone cost scale.

Score(A vs B) = sum(weights of peaks only A explains) - sum(weights of peaks only B explains).
Positive means the evidence favours A.
"""
import json
import sys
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
import p7  # noqa: E402

H, PROTON = 1.00782503223, 1.00727646662
SHIFTS = (-2, -1, 0, 1, 2, 3)


@lru_cache(maxsize=40000)
def frag_costs(smiles):
    """{rounded neutral mass: cheapest cut count} for 1- and 2-bond acyclic single-bond cuts."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return ()
    out = {round(Descriptors.ExactMolWt(mol), 4): 0}
    bonds = [b.GetIdx() for b in mol.GetBonds()
             if b.GetBondType() == Chem.BondType.SINGLE and not b.IsInRing()]
    for i, bi in enumerate(bonds):
        for cut in ([bi], *[[bi, bj] for bj in bonds[i + 1:]]):
            try:
                pieces = Chem.GetMolFrags(Chem.FragmentOnBonds(mol, cut, addDummies=False),
                                         asMols=True, sanitizeFrags=False)
            except Exception:
                continue
            for p in pieces:
                try:
                    m = round(Descriptors.ExactMolWt(p), 4)
                except Exception:
                    continue
                if m >= 35 and out.get(m, 9) > len(cut):
                    out[m] = len(cut)
    return tuple(sorted(out.items()))


def explain(smiles, neutral):
    """Per peak: cheapest cut count that explains it, or -1."""
    table = frag_costs(smiles)
    best = np.full(len(neutral), -1, dtype=int)
    if not table:
        return best
    masses = np.array([m for m, _ in table])
    costs = np.array([c for _, c in table])
    order = np.argsort(masses)
    masses, costs = masses[order], costs[order]
    tol = np.maximum(.004, 15e-6 * np.maximum(neutral, 1.))
    for dh in SHIFTS:
        cand = masses + dh * H
        pos = np.searchsorted(cand, neutral)
        for idx in (np.maximum(pos - 1, 0), np.minimum(pos, len(cand) - 1)):
            ok = np.abs(cand[idx] - neutral) <= tol
            c = costs[idx]
            upd = ok & ((best < 0) | (c < best))
            best[upd] = c[upd]
    return best


def differential(a_smiles, b_smiles, scans):
    """Summed exclusive-mass evidence for a over b, across the acquisitions."""
    total = 0.
    for mz, inten, sign, prec in scans:
        keep = (mz >= 60) & (mz <= prec - 5)
        if not keep.any():
            continue
        mzk, ik = mz[keep], inten[keep]
        neutral = mzk - sign * PROTON
        ca, cb = explain(a_smiles, neutral), explain(b_smiles, neutral)
        only_a, only_b = (ca >= 0) & (cb < 0), (cb >= 0) & (ca < 0)
        w = ik ** .59
        total += float((w[only_a] * np.exp(-100. * ca[only_a] / 150.)).sum()
                       - (w[only_b] * np.exp(-100. * cb[only_b] / 150.)).sum())
    return total


@lru_cache(maxsize=40000)
def formula(s):
    m = Chem.MolFromSmiles(s)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else None


def main():
    t = pd.read_csv(ROOT / 'exp03/base531/results/replay_ranked.csv', dtype=str, keep_default_na=False)
    lists = {m: s.split(';') for m, s in t.iloc[:, :2].values}
    lab = json.loads((ROOT / 'exp03/panel/labels.json').read_text(encoding='utf-8'))
    truth = {r['molecule_id']: r.get('truth_metric_key') or r['key'] for r in lab}
    obs = pd.read_parquet(ROOT / 'exp100/out/w_base/effective_query_spectra.parquet',
                          columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs',
                                   'ms2_normalized_intensities'])
    scans = {}
    for m, g in obs.groupby('molecule_id'):
        acc = []
        for r in g.itertuples(index=False):
            sign = 1 if r.adduct == '[M+H]+' else (-1 if r.adduct == '[M-H]-' else 0)
            if sign == 0:
                continue
            mz = np.asarray(r.ms2_mzs, float)
            it = np.asarray(r.ms2_normalized_intensities, float)
            n = min(len(mz), len(it))
            mz, it = mz[:n], it[:n]
            ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
            if ok.sum() < 4:
                continue
            prec = float(r.precursor_mz) if np.isfinite(float(r.precursor_mz or 0)) else float(mz[ok].max())
            acc.append((mz[ok], it[ok] / it[ok].max(), sign, prec))
        if acc:
            scans[m] = acc

    rescue, control = [], []
    for m, row in lists.items():
        if m not in truth or m not in scans:
            continue
        keys = [p7.mk(s) for s in row]
        if truth[m] not in keys:
            continue
        pos = keys.index(truth[m])
        fl = formula(row[0])
        if pos == 0:
            rivals = [i for i in range(1, len(row)) if formula(row[i]) == fl]
            if rivals:
                control.append((m, rivals))
        elif 1 <= pos <= 12 and formula(row[pos]) == fl:
            rescue.append((m, pos))

    print(f'cohorts: rescuable {len(rescue)} | currently-correct heads with a same-formula rival {len(control)}\n')
    won = ties = 0
    for m, pos in rescue:
        row = lists[m]
        d = differential(row[pos], row[0], scans[m])
        won += d > 0
        ties += d == 0
        print(f'  rescue {m} truth at {pos + 1:2d} | differential {d:+.4f} -> '
              f'{"FAVOURS TRUTH" if d > 0 else ("exact tie" if d == 0 else "favours leader")}')
    broken = 0
    for m, rivals in control:
        row = lists[m]
        worst = max((differential(row[i], row[0], scans[m]), i) for i in rivals)
        broken += worst[0] > 0
        print(f'  control {m} | best rival differential {worst[0]:+.4f} at {worst[1] + 1:2d} -> '
              f'{"WOULD BREAK IT" if worst[0] > 0 else "truth holds"}')
    print(f'\nZ-3 favours the truth in {won} of {len(rescue)} (exact ties: {ties})')
    print(f'Z-3 would break {broken} of {len(control)} correct heads')
    print(f"criterion was >=6 wins and <=1 loss -> {'PASSES' if won >= 6 and broken <= 1 else 'FAILS'}")


if __name__ == '__main__':
    main()
