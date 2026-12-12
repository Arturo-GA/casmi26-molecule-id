"""EXP102 Z-1: does an unexplained-intensity penalty prefer the truth over a wrong same-formula leader?

Implemented from the spec rather than reusing any extracted pipeline code:

    score = (explained intensity - unexplained intensity) / total intensity

A peak counts as explained when its neutral mass matches a fragment reachable by cutting 1 or 2
acyclic single bonds, allowing the usual hydrogen shifts, within max(0.004 Da, 15 ppm).

Measured on the Rypar panel, both directions, because a reranker that only ever helps is a reranker
that has not been tested:
  - RESCUES: queries whose truth sits at ranks 2..13 behind a WRONG leader of the SAME formula - how
    often does Z-1 score the truth above that leader?
  - LOSSES: queries whose leader is already CORRECT and that have a same-formula rival in the top 25 -
    how often would Z-1 put the rival above the truth? Those are the heads it would break.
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

RANKED = ROOT / 'exp03/base531/results/replay_ranked.csv'
H = 1.00782503223
PROTON = 1.00727646662


@lru_cache(maxsize=40000)
def fragments(smiles):
    """Neutral masses reachable by cutting 1 or 2 acyclic single bonds."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return ()
    total = Descriptors.ExactMolWt(mol)
    bonds = [b.GetIdx() for b in mol.GetBonds()
             if b.GetBondType() == Chem.BondType.SINGLE and not b.IsInRing()]
    out = {total}
    for i, bi in enumerate(bonds):
        for cut in ([bi], *[[bi, bj] for bj in bonds[i + 1:]]):
            try:
                frag = Chem.FragmentOnBonds(mol, cut, addDummies=False)
                pieces = Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False)
            except Exception:
                continue
            for p in pieces:
                try:
                    m = Descriptors.ExactMolWt(p)
                except Exception:
                    continue
                if m >= 35:
                    out.add(round(m, 5))
    return tuple(sorted(out))


def z1(smiles, scans):
    """Explained minus unexplained share of intensity, best over the acquisitions."""
    frags = np.asarray(fragments(smiles))
    if not len(frags):
        return float('-inf')
    best = float('-inf')
    for mz, inten, sign in scans:
        neutral = mz - sign * PROTON
        hit = np.zeros(len(neutral), dtype=bool)
        for dh in (-2, -1, 0, 1, 2, 3):
            cand = frags + dh * H
            pos = np.searchsorted(cand, neutral)
            lo = np.abs(cand[np.maximum(pos - 1, 0)] - neutral)
            hi = np.abs(cand[np.minimum(pos, len(cand) - 1)] - neutral)
            near = np.minimum(lo, hi)
            hit |= near <= np.maximum(.004, 15e-6 * np.maximum(neutral, 1.))
        tot = inten.sum()
        if tot <= 0:
            continue
        best = max(best, float((inten[hit].sum() - inten[~hit].sum()) / tot))
    return best


@lru_cache(maxsize=40000)
def formula(s):
    m = Chem.MolFromSmiles(s)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else None


def main():
    t = pd.read_csv(RANKED, dtype=str, keep_default_na=False)
    lists = {m: s.split(';') for m, s in t.iloc[:, :2].values}
    lab = json.loads((ROOT / 'exp03/panel/labels.json').read_text(encoding='utf-8'))
    truth = {r['molecule_id']: r.get('truth_metric_key') or r['key'] for r in lab}
    obs = pd.read_parquet(ROOT / 'exp100/out/w_base/effective_query_spectra.parquet',
                          columns=['molecule_id', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities'])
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
            acc.append((mz[ok], it[ok] / it[ok].max(), sign))
        if acc:
            scans[m] = acc

    rescue, loss, skipped = [], [], 0
    for m, row in lists.items():
        if m not in truth or m not in scans:
            skipped += 1
            continue
        keys = [p7.mk(s) for s in row]
        tk = truth[m]
        if tk not in keys:
            continue
        pos = keys.index(tk)
        fl = formula(row[0])
        if pos == 0:
            rivals = [i for i in range(1, len(row)) if formula(row[i]) == fl]
            if rivals:
                loss.append((m, 0, rivals))
        elif 1 <= pos <= 12 and formula(row[pos]) == fl:
            rescue.append((m, pos, None))

    print(f'Rypar: {len(lists)} queries | skipped for missing spectra/labels {skipped}')
    print(f'cohorts: rescues (truth at 2..13, same formula as a wrong leader) {len(rescue)} | '
          f'losses (leader correct, same-formula rival in top 25) {len(loss)}\n')

    won = 0
    for m, pos, _ in rescue:
        row = lists[m]
        s_lead, s_truth = z1(row[0], scans[m]), z1(row[pos], scans[m])
        ok = s_truth > s_lead
        won += ok
        print(f'  rescue {m} truth at {pos + 1:2d} | leader {s_lead:+.4f} truth {s_truth:+.4f} '
              f'-> {"PREFERS TRUTH" if ok else "keeps leader"}')
    broken = 0
    for m, _, rivals in loss:
        row = lists[m]
        s_truth = z1(row[0], scans[m])
        best = max((z1(row[i], scans[m]), i) for i in rivals)
        bad = best[0] > s_truth
        broken += bad
        print(f'  control {m} | truth(lead) {s_truth:+.4f} best rival {best[0]:+.4f} at '
              f'{best[1] + 1:2d} -> {"WOULD BREAK IT" if bad else "truth holds"}')
    print(f'\nZ-1 prefers the truth in {won} of {len(rescue)} rescuable queries')
    print(f'Z-1 would break {broken} of {len(loss)} currently-correct heads')


if __name__ == '__main__':
    main()


if __name__ == '__main__':
    main()
