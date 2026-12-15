"""MIST-FT, pod side: slim table -> MIST token arrays and packed Morgan-4096 targets.

  python featurize.py --slim in/mist_slim.parquet --out feat [--ppm 20] [--workers 40]
Tokens follow the repository's featurisation (process_spec_file, sub-formula assignment at 20 ppm, the ten most
intense annotated fragments, then one CLS token with the precursor formula). The assignment uses a sorted-mass search
instead of the repository's full distance matrix; the first --check rows are compared with the repository's own
functions and the run stops if any differs.
Output: feat/{form_vec.npy int16 [N,11,18], intens.npy float16 [N,11], ion.npy uint8 [N], length.npy uint8 [N],
mol.npy int32 [N], row.npy int64 [N], fold.npy uint8 [N] (0 train, 1 val, 2 test)}, feat/mols.parquet, feat/fps.npy
(uint8 [M,512], little-endian packed bits).
"""
import argparse
import functools
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, '/workspace/frigid/FRIGID/src')
from mist import utils as U  # noqa: E402

RDLogger.DisableLog('rdApp.*')
MAXP = 10
FOLD = {'train': 0, 'val': 1, 'test': 2}
G = {}


@functools.lru_cache(maxsize=16)
def subsets_sorted(form):
    cross, masses = U.get_all_subsets(form)
    o = np.argsort(masses, kind='stable')
    return cross[o], masses[o]


def spec_of(peaks, parent_mz):
    arrs = [('s%d' % i, np.column_stack([np.asarray(m, np.float64), np.asarray(t, np.float64)])) for i, (m, t) in enumerate(peaks) if len(m)]
    return U.process_spec_file({'parentmass': parent_mz}, arrs) if arrs else None


def tokens_fast(peaks, parent_mz, form, ion, ppm):
    """-> (form_vec [n,18] float32, intens [n] float32, ion index); fragments by intensity, CLS last."""
    spec = spec_of(peaks, parent_mz)
    root = U.formula_to_dense(form)
    if spec is None or len(spec) == 0 or ion not in U.ION_LST:
        fr, it = np.zeros((0, len(root))), np.zeros(0)
    else:
        cross, masses = subsets_sorted(form)
        mi = masses + U.ion_to_mass[ion]
        sm, si = spec[:, 0], spec[:, 1]
        j = np.searchsorted(mi, sm)
        j0, j1 = np.clip(j - 1, 0, len(mi) - 1), np.clip(j, 0, len(mi) - 1)
        pick = np.where(np.abs(sm - mi[j0]) <= np.abs(mi[j1] - sm), j0, j1)
        ok = U.clipped_ppm(np.abs(sm - mi[pick]), sm) < ppm
        fr, it = cross[pick[ok]], si[ok]
    order = np.argsort(it)[::-1][:MAXP]
    fv = np.concatenate([fr[order], root[None]], 0).astype(np.float32)
    return fv, np.concatenate([it[order], [1.0]]).astype(np.float32), int(U.get_ion_idx(ion))


def tokens_repo(peaks, parent_mz, form, ion, ppm):
    """The same through the repository's own assignment (reference for the parity check)."""
    spec = spec_of(peaks, parent_mz)
    tree = U.get_output_dict('x', spec, form, 'ppm', ppm, ion)
    tbl = tree['output_tbl'] or {'formula': [], 'ms2_inten': [], 'ions': []}
    inten = np.asarray(tbl['ms2_inten'], np.float64)
    order = np.argsort(inten)[::-1][:MAXP]
    forms = [U.formula_to_dense(tbl['formula'][i]) for i in order] + [U.formula_to_dense(form)]
    return np.stack(forms).astype(np.float32), np.asarray([float(inten[i]) for i in order] + [1.0], np.float32), int(U.get_ion_idx(ion))


def chunk(args):
    lo, hi = args
    n = hi - lo
    fv = np.zeros((n, MAXP + 1, 18), np.int16)
    it = np.zeros((n, MAXP + 1), np.float16)
    ion = np.zeros(n, np.uint8)
    ln = np.zeros(n, np.uint8)
    for k in range(lo, hi):
        form = G['form'][G['mol'][k]]
        a, b, c = tokens_fast([(G['mz'][k], G['it'][k])], float(G['prec'][k]), form, G['ion'][k], G['ppm'])
        fv[k - lo, :len(b)] = a
        it[k - lo, :len(b)] = b
        ion[k - lo] = c
        ln[k - lo] = len(b)
    return lo, fv, it, ion, ln


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--slim', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ppm', type=float, default=20.0)
    ap.add_argument('--workers', type=int, default=40)
    ap.add_argument('--check', type=int, default=400)
    ap.add_argument('--max-subsets', type=float, default=4e6)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(a.slim)
    mols = d.drop_duplicates('ik14')[['ik14', 'smiles', 'fold', 'lib']].reset_index(drop=True)
    forms, fps, keep = [], [], []
    for s in mols.smiles:
        m = Chem.MolFromSmiles(s)
        f, ok = None, False
        if m is not None:
            try:
                f = U.standardize_form(CalcMolFormula(m).replace('+', '').replace('-', ''))
                v = U.formula_to_dense(f)
                ok = float(np.prod(v[v > 0] + 1)) <= a.max_subsets
            except Exception:
                ok = False
        forms.append(f)
        keep.append(ok)
        bits = np.zeros(4096, np.uint8)
        if ok:
            bits[list(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=4096).GetOnBits())] = 1
        fps.append(np.packbits(bits, bitorder='little'))
    mols['formula'] = forms
    mols['ok'] = keep
    mols = mols[mols.ok].drop(columns='ok').reset_index(drop=True)
    fps = np.stack([f for f, k in zip(fps, keep) if k])
    idx = {k: i for i, k in enumerate(mols.ik14)}
    d = d[d.ik14.isin(idx)].copy()
    d['adduct'] = [U.standardize_adduct(x) for x in d.adduct]
    d['mol'] = d.ik14.map(idx).astype(np.int32)
    d = d.sort_values(['mol', 'row']).reset_index(drop=True)
    print('spectra', len(d), '| molecules', len(mols), '| dropped molecules (elements or size)', int(len(keep) - sum(keep)), '|', round(time.time() - t0), 's', flush=True)
    G.update(form=mols.formula.tolist(), mol=d.mol.to_numpy(), mz=d.mz.tolist(), it=d.it.tolist(), prec=d.precursor.to_numpy(), ion=d.adduct.tolist(), ppm=a.ppm)
    # parity of the fast assignment with the repository's functions
    rng = np.random.default_rng(0)
    bad = 0
    for k in rng.choice(len(d), min(a.check, len(d)), replace=False):
        args = ([(G['mz'][k], G['it'][k])], float(G['prec'][k]), G['form'][G['mol'][k]], G['ion'][k], a.ppm)
        x, y = tokens_fast(*args), tokens_repo(*args)
        if x[0].shape != y[0].shape or not np.array_equal(x[0], y[0]) or not np.allclose(x[1], y[1], atol=1e-6) or x[2] != y[2]:
            bad += 1
    print('fast assignment vs repository on', min(a.check, len(d)), 'spectra: different', bad, flush=True)
    assert bad == 0, 'the fast assignment does not reproduce the repository'
    N = len(d)
    FV = np.zeros((N, MAXP + 1, 18), np.int16)
    IT = np.zeros((N, MAXP + 1), np.float16)
    ION = np.zeros(N, np.uint8)
    LN = np.zeros(N, np.uint8)
    step = 2000
    tasks = [(i, min(i + step, N)) for i in range(0, N, step)]
    with Pool(a.workers) as pool:
        for n, (lo, fv, it, ion, ln) in enumerate(pool.imap_unordered(chunk, tasks)):
            FV[lo:lo + len(ln)], IT[lo:lo + len(ln)], ION[lo:lo + len(ln)], LN[lo:lo + len(ln)] = fv, it, ion, ln
            if n % 40 == 0:
                print(n, 'of', len(tasks), 'chunks |', round(time.time() - t0), 's', flush=True)
    np.save(out / 'form_vec.npy', FV)
    np.save(out / 'intens.npy', IT)
    np.save(out / 'ion.npy', ION)
    np.save(out / 'length.npy', LN)
    np.save(out / 'mol.npy', d.mol.to_numpy().astype(np.int32))
    np.save(out / 'row.npy', d.row.to_numpy().astype(np.int64))
    np.save(out / 'fold.npy', d.fold.map(FOLD).to_numpy().astype(np.uint8))
    np.save(out / 'fps.npy', fps)
    mols.to_parquet(out / 'mols.parquet', index=False)
    fr = LN.astype(int) - 1
    print('rows', N, '| by fold', d.fold.value_counts().to_dict(), '| annotated fragments per spectrum mean', float(fr.mean()), '| spectra without any', int((fr == 0).sum()),
          '| bits on per molecule mean', float(np.unpackbits(fps, axis=1).sum(1).mean()))
    print('FEATURIZE_DONE', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
