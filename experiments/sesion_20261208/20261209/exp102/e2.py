"""EXP102 E-2: two cheap final post-processes on the replayed 0.532 lists (exp100/out/w_base/submission.csv = arm1):
  EX  : published-example exclusion - candidates whose InChIKey-14 is an enveda-np-examples structure (train.parquet,
        ingest_lib == 'enveda-np-examples') go to the end of their list (they are published, so not hidden answers).
        Only measurable on p294 + p63 (the NP-250 panel's truths ARE the examples, so it is reported but meaningless).
  MT8 : hewulayu's MASS-TOP8 (public notebook casmi26-mass-top8-ours): positions 2..8 stably partitioned so that
        candidates within 7 ppm of center -1.5 ppm of the molecule's median neutral mass come first; rank 1 pinned.
Paired bootstrap CI vs the unchanged lists, firsts gained/lost."""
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
tr = pd.read_parquet(r'C:\casmi_data\competitions\enveda-CASMI26-molecule-id-mass-spectra\train.parquet', columns=['ingest_lib', 'inchikey14'])
EX = set(tr.loc[tr.ingest_lib == 'enveda-np-examples', 'inchikey14'].dropna())
te = pd.read_parquet(ROOT / 'exp98/in607/blind/casmi_blind_panel.parquet', columns=['molecule_id', 'precursor_mz', 'adduct'])
ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
       '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
te['nm'] = pd.to_numeric(te.precursor_mz, errors='coerce') - te.adduct.map(ADD)
NM = te[np.isfinite(te.nm) & (te.nm > 50)].groupby('molecule_id').nm.median().to_dict()
MW = {}


def mw(s):
    if s not in MW:
        m = Chem.MolFromSmiles(s)
        MW[s] = float(Descriptors.ExactMolWt(m)) if m is not None else None
    return MW[s]


def ex(m, c):
    K = [p7.mk(s) for s in c]
    return [s for s, k in zip(c, K) if k not in EX] + [s for s, k in zip(c, K) if k in EX]


def mt8(m, c, band=7.0, top=8, center=-1.5):
    nm = NM.get(m)
    if not nm:
        return c
    def ok(s):
        w = mw(s)
        return w is not None and abs((w - nm) / nm * 1e6 - center) <= band
    k = min(len(c), top); idx = list(range(1, k))
    keep = [i for i in idx if ok(c[i])]; drop = [i for i in idx if not ok(c[i])]
    return [c[0]] + [c[i] for i in keep + drop] + c[k:] if keep and drop else c


rng = np.random.default_rng(11)
for name, f in (('EX', ex), ('MT8', mt8), ('EX+MT8', lambda m, c: mt8(m, ex(m, c)))):
    for g in ('p294', 'p63', 'np250'):
        ms = [m for m in L if p7.LAB[m][1] == g]
        a = np.array([p7.rr([p7.mk(s) for s in L[m]], p7.LAB[m][0]) for m in ms])
        b = np.array([p7.rr([p7.mk(s) for s in f(m, L[m])], p7.LAB[m][0]) for m in ms])
        d = b - a
        ch = sum(f(m, L[m]) != L[m] for m in ms)
        print(f'{name:7s} {g:6s} n={len(ms)} changed={ch:3d} {a.mean():.4f}->{b.mean():.4f} d={d.mean():+.4f} {p7.ci(d, rng)} '
              f'+{int(((b == 1) & (a < 1)).sum())}/-{int(((a == 1) & (b < 1)).sum())} wins {int((d > 0).sum())} losses {int((d < 0).sum())}', flush=True)
