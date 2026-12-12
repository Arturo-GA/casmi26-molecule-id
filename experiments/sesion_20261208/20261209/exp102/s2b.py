"""EXP102 S-2b: RDKit's natural-product likeness (Contrib/NP_Score, publicnp.model.gz - ships inside the rdkit wheel the
kernel already attaches, so no new data) as an extra column on the VT block, on the Q-1 proxy panel: for each query the
truth is taken out of the pipeline list and handed to the VT channel with its real VT score, then the VT candidates are
ordered by z(VT score) + w * z(NP likeness) before the merge. Half the queries pick w, the other half confirms it.
Control: the same queries unmasked. Reuses exp101/q1.py's masking (place)."""
import sys
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import RDConfig

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
sys.path.insert(0, str(Path(RDConfig.RDContribDir) / 'NP_Score'))
import npscorer  # noqa: E402
import p7  # noqa: E402
import q1  # noqa: E402  (builds the eligible set and the masking helper)
import vt_core  # noqa: E402

FS = npscorer.readNPModel()
_NP = {}


def npl(s):
    if s not in _NP:
        m = Chem.MolFromSmiles(s)
        _NP[s] = float(npscorer.scoreMol(m, FS)) if m is not None else np.nan
    return _NP[s]


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros(len(v))
    out = np.zeros(len(v)); mu, sd = v[ok].mean(), v[ok].std() or 1.0
    out[ok] = (v[ok] - mu) / sd
    return out


def reorder(d, w):
    """New channel record with the candidates re-sorted by z(s) + w * z(NP likeness)."""
    if not w:
        return d
    sc = z(d['s']) + w * z([npl(x) for x in d['smiles']])
    o = np.argsort(-sc, kind='stable')
    return dict(d, smiles=[d['smiles'][i] for i in o], keys=[d['keys'][i] for i in o], s=[d['s'][i] for i in o])


def main():
    rows = q1.elig
    rng = np.random.default_rng(23)
    half = rng.permutation(len(rows)) < len(rows) // 2
    RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'fill': [3, 8], 'cmp1': True}
    res = {}
    for w in (0.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0):
        for masked in (True, False):
            rr = []
            for m, i, L, d in rows:
                dd = reorder(d, w)
                if masked:
                    out = q1.place(RULE, False, L, dd, m, True, i)
                else:
                    out = vt_core.merge(L, dd, RULE)
                rr.append(p7.rr([p7.mk(s) for s in out], p7.LAB[m][0]))
            res[(w, masked)] = np.array(rr)
    for w in res and sorted({k[0] for k in res}):
        for masked in (True, False):
            a, b = res[(0.0, masked)], res[(w, masked)]
            for part, sel in (('pick', half), ('confirm', ~half)):
                d = (b - a)[sel]
                print(f'w={w:+.2f} {"masked " if masked else "control"} {part:7s} n={sel.sum()} '
                      f'{a[sel].mean():.4f}->{b[sel].mean():.4f} d={d.mean():+.4f} {p7.ci(d, rng)} '
                      f'wins {int((d > 0).sum())} losses {int((d < 0).sum())}', flush=True)


if __name__ == '__main__':
    main()
