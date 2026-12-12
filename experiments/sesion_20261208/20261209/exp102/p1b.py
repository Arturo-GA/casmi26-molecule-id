"""EXP102 P-1b: measure the HSQC-Atlas tail layer on the 607-molecule panel.

Layer: for each molecule, take the Atlas structures that are absent from our pool and inside
+-10 ppm of the median neutral mass, keep the K cheapest slots, and append them at the END of the
list (positions 26-), then truncate back to 25. That displaces whatever sat at the original ranks
26-K..25, so the measurement has to show the trade: new truths recovered against truths pushed out.
Reports per panel group, with a bootstrap CI, for K = 1, 2, 3, 5, and for ranking the window
candidates by NP-likeness (the pool's own np_likeness column is not available for absent structures,
so we use RDKit's NP score) versus leaving them in mass order.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import RDConfig
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
sys.path.insert(0, str(Path(RDConfig.RDContribDir) / 'NP_Score'))
sys.path.insert(0, r'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\tools')
import npscorer  # noqa: E402
import p7  # noqa: E402
import metric_key as MK  # noqa: E402

ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
       '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
SUB = ROOT / 'exp100/out/w_base/submission.csv'
SPEC = ROOT / 'exp100/out/w_base/effective_query_spectra.parquet'
FS = npscorer.readNPModel()


def main():
    eq = pd.read_parquet(SPEC, columns=['molecule_id', 'precursor_mz', 'adduct'])
    eq['nm'] = pd.to_numeric(eq.precursor_mz, errors='coerce') - eq.adduct.map(ADD)
    eq = eq[np.isfinite(eq.nm) & (eq.nm > 50)]
    neutral = {str(k): float(v) for k, v in eq.groupby('molecule_id').nm.median().items()}

    a = pd.read_csv(HERE / 'hsqc_atlas/structures.csv')
    a['k14'] = a.inchikey.astype(str).str[:14]
    pk = set(pd.read_parquet(ROOT / 'research_wide/catalogue_inputs/casmi26-v2-pool/pool_meta.parquet',
                             columns=['key']).key.astype(str))
    rows = []
    for s, k in zip(a[~a.k14.isin(pk)].drop_duplicates('k14').smiles_final.astype(str),
                    a[~a.k14.isin(pk)].drop_duplicates('k14').k14):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        rows.append((s, float(ExactMolWt(m)), MK.metric_key(s), float(npscorer.scoreMol(m, FS))))
    ab = pd.DataFrame(rows, columns=['smiles', 'mass', 'mkey', 'np']).sort_values('mass').reset_index(drop=True)
    mass = ab.mass.to_numpy()
    print(f'insertable atlas structures {len(ab)}', flush=True)

    d = pd.read_csv(SUB, dtype=str, keep_default_na=False)
    panel = [(m, s) for m, s in d.iloc[:, :2].values if m in p7.LAB and m in neutral]
    base_keys = {m: [p7.mk(x) for x in s.split(';')[:25]] for m, s in panel}
    win = {}
    for m, _ in panel:
        nm = neutral[m]
        i, j = np.searchsorted(mass, nm * (1 - 10e-6)), np.searchsorted(mass, nm * (1 + 10e-6))
        win[m] = ab.iloc[i:j]

    rng = np.random.default_rng(1234)
    groups = sorted({p7.LAB[m][1] for m, _ in panel})
    # pos: 0 = append at the end (tail), n = insert at rank n, 'gaps' = only into lists under 25
    for by_np in (False, True):
        for K, pos in ((1, 0), (2, 0), (3, 0), (5, 0), (1, 3), (1, 4), (2, 3), (3, 'gaps')):
            delta = {g: [] for g in groups}
            touched = 0
            for m, _ in panel:
                t = p7.LAB[m][0]
                K0 = base_keys[m]
                w = win[m]
                if by_np and len(w) > 1:
                    w = w.sort_values('np', ascending=False)
                new = [k for k in w.mkey.tolist()[:K] if k and k not in K0]
                if pos == 'gaps' and len(K0) >= 25:
                    new = []
                if new:
                    touched += 1
                if not new:
                    merged = K0[:25]
                elif pos in (0, 'gaps'):
                    merged = (K0 + new)[:25] if len(K0) < 25 else K0[:25 - len(new)] + new
                else:
                    i = pos - 1
                    merged = (K0[:i] + new + K0[i:])[:25]
                delta[p7.LAB[m][1]].append(p7.rr(merged, t) - p7.rr(K0, t))
            tag = (f'K={K} at={"tail" if pos == 0 else pos} order={"NP-likeness" if by_np else "mass"} '
                   f'touched {touched}')
            out = []
            for g in groups:
                v = np.array(delta[g])
                out.append(f'{g} n={len(v)} d={v.mean():+.5f} {p7.ci(v, rng)} '
                           f'w{int((v > 0).sum())}/l{int((v < 0).sum())}')
            print(tag, '|', '  '.join(out), flush=True)


if __name__ == '__main__':
    main()
