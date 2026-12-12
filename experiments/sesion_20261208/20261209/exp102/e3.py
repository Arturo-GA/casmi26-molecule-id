"""EXP102 E-3: sweep MASS-TOP8's two knobs on the replayed 0.532 panel, plus one orthogonal variant.

Why this and not more tail layers: inserting a brand-new candidate at ranks 23-25 is worth at most
1/24 of a reciprocal rank, i.e. ~0.00007 per truth recovered over 607 molecules, so even the
HSQC-Atlas's 3 reachable truths cap out near 0.0002. Only a mid-list reordering (ranks 2..top) can
move a thousandth, which is exactly MASS-TOP8's shape. So: is band 7 / top 8 the best setting on our
own panels, and does demoting by |ppm| as a sort (rather than a two-way partition) do better?

Rank 1 is never touched in any arm. Reported per panel group with a paired bootstrap CI.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

W = ROOT / 'exp100/out/w_base'
sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
L = {m: [t for t in s.split(';') if t][:25] for m, s in sub.iloc[:, :2].values if m in p7.LAB}
te = pd.read_parquet(ROOT / 'exp98/in607/blind/casmi_blind_panel.parquet',
                     columns=['molecule_id', 'precursor_mz', 'adduct'])
ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
       '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
te['nm'] = pd.to_numeric(te.precursor_mz, errors='coerce') - te.adduct.map(ADD)
NM = te[np.isfinite(te.nm) & (te.nm > 50)].groupby('molecule_id').nm.median().to_dict()
MW = {}


def mw(s):
    if s not in MW:
        m = Chem.MolFromSmiles(s)
        MW[s] = float(Descriptors.ExactMolWt(m)) if m is not None else None
    return MW[s]


def dist(m, s, center):
    nm, w = NM.get(m), mw(s)
    return None if not nm or w is None else abs((w - nm) / nm * 1e6 - center)


def partition(m, c, band, top, center=-1.5):
    """MASS-TOP8 as shipped: stable two-way partition of positions 2..top."""
    k = min(len(c), top)
    idx = list(range(1, k))
    keep = [i for i in idx if (d := dist(m, c[i], center)) is not None and d <= band]
    drop = [i for i in idx if i not in keep]
    return [c[0]] + [c[i] for i in keep + drop] + c[k:] if keep and drop else c


def bysort(m, c, top, center=-1.5):
    """Variant: sort positions 2..top by |ppm - center| instead of partitioning in two."""
    k = min(len(c), top)
    idx = list(range(1, k))
    if len(idx) < 2:
        return c
    big = 1e9
    order = sorted(idx, key=lambda i: (dist(m, c[i], center) if dist(m, c[i], center) is not None else big, i))
    return [c[0]] + [c[i] for i in order] + c[k:]


def main():
    rng = np.random.default_rng(11)
    arms = [(f'part band={b} top={t}', (lambda b, t: (lambda m, c: partition(m, c, b, t)))(b, t))
            for b in (5.0, 7.0, 9.0) for t in (5, 8, 12, 25)]
    arms += [(f'sort top={t}', (lambda t: (lambda m, c: bysort(m, c, t)))(t)) for t in (5, 8, 12)]
    for name, f in arms:
        line, tot = [], []
        for g in ('p294', 'p63', 'np250'):
            ms = [m for m in L if p7.LAB[m][1] == g]
            a = np.array([p7.rr([p7.mk(s) for s in L[m]], p7.LAB[m][0]) for m in ms])
            b = np.array([p7.rr([p7.mk(s) for s in f(m, L[m])], p7.LAB[m][0]) for m in ms])
            d = b - a
            tot.append(d)
            line.append(f'{g} d={d.mean():+.5f} w{int((d > 0).sum())}/l{int((d < 0).sum())}')
        allp = np.concatenate(tot)
        print(f'{name:22s} | ' + '  '.join(line) +
              f' | all607 d={allp.mean():+.5f} {p7.ci(allp, rng)}', flush=True)


if __name__ == '__main__':
    main()
