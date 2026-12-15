"""FRIGID-BENCH / MIST, pod side: Morgan-4096 bit probabilities of a public MIST encoder for OUR spectra.

  python mist_fp.py --spectra in/I_test.parquet --formulas io/formulas.parquet --ckpt ckpt/mist_msg_aug.ckpt --out io/mist_msg_aug.npz [--ppm 20]

Spectra table: molecule_id, spectrum_id, adduct, precursor_mz, ms2_mzs, ms2_normalized_intensities (no identities).
Formula table: molecule_id, tag, formula (one row per molecule and formula hypothesis, e.g. tag "true" or "lead").
Featurisation = the repository's own functions (process_spec_file, get_output_dict, formula_to_dense) and the token
layout of PeakFormula with max_peaks=10: the ten most intense annotated fragments, then one CLS token with the
precursor formula. Two readings per molecule and formula: "spec" (mean of the per-spectrum probabilities, as the
MassSpecGym checkpoint is trained) and "merged" (one spectrum per adduct with every collision energy merged, as the
CANOPUS checkpoint is trained). Output: npz with ids, tags, probabilities (float16) and coverage counts.
Parity with the public training inputs at 20 ppm is checked by mist_parity.py.
"""
import argparse
import functools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path('/workspace/frigid/FRIGID')
sys.path.insert(0, str(REPO / 'src'))
from mist import utils as U  # noqa: E402
from mist.models.checkpoint import load_mist_checkpoint  # noqa: E402
from mist.utils import spectra_utils as SU  # noqa: E402

SU.get_all_subsets = functools.lru_cache(maxsize=8)(SU.get_all_subsets)          # same formula for every spectrum of a molecule
MAXP = 10
G = {}


def n_subsets(formula):
    v = U.formula_to_dense(formula)
    return float(np.prod(v[v > 0] + 1))


def tokens(peaks, parent_mz, formula, ion, ppm):
    """peaks: list of (mz, intensity) arrays to merge -> (form_vec [n,18], intens [n], ion index, n fragments, explained share)."""
    arrs = [('s%d' % i, np.column_stack([np.asarray(m, np.float64), np.asarray(t, np.float64)])) for i, (m, t) in enumerate(peaks) if len(m)]
    spec = U.process_spec_file({'parentmass': parent_mz}, arrs) if arrs else None
    tree = U.get_output_dict('x', spec, formula, 'ppm', ppm, ion)
    tbl = tree['output_tbl'] or {'formula': [], 'ms2_inten': [], 'ions': []}
    inten = np.asarray(tbl['ms2_inten'], np.float64)
    order = np.argsort(inten)[::-1][:MAXP]
    forms = [U.formula_to_dense(tbl['formula'][i]) for i in order] + [U.formula_to_dense(formula)]
    its = [float(inten[i]) for i in order] + [1.0]
    total = float(np.square(spec[:, 1]).sum()) if spec is not None and len(spec) else 0.0
    expl = float(np.square(inten).sum()) / total if total > 0 else 0.0
    return np.stack(forms).astype(np.float32), np.asarray(its, np.float32), int(U.get_ion_idx(ion)), len(order), expl


def batch_of(items):
    n = len(items)
    L = max(len(x[1]) for x in items)
    fv = torch.zeros(n, L, 18)
    it = torch.zeros(n, L)
    ty = torch.zeros(n, L, dtype=torch.long)
    io = torch.zeros(n, L)
    npk = torch.zeros(n, dtype=torch.long)
    for i, (f, t, ion, _, _) in enumerate(items):
        k = len(t)
        fv[i, :k] = torch.from_numpy(f)
        it[i, :k] = torch.from_numpy(t)
        ty[i, k - 1] = 3                                   # CLS is the last real token; fragments are type 0
        io[i, :k] = ion
        npk[i] = k
    return dict(form_vec=fv, intens=it, types=ty, ion_vec=io, num_peaks=npk, instruments=torch.zeros(n))


def work(j):
    """Featurise every spectrum of one formula row (may run in a worker process; reads the module global G)."""
    mid, formula = G['fm'][j]
    g = G['by'].get(mid)
    if g is None:
        return j, [], [], None, 'no_spectra'
    try:
        form = U.standardize_form(formula)
        if n_subsets(form) > G['max_subsets']:
            return j, [], [], None, 'too_many_subsets'
    except Exception:
        return j, [], [], None, 'bad_formula'
    spec_items, merged_items, frag, expl, per_ion = [], [], [], [], {}
    for s in g:
        try:
            ion = U.standardize_adduct(str(s[0]))
        except ValueError:
            continue
        x = tokens([(s[2], s[3])], float(s[1]), form, ion, G['ppm'])
        spec_items.append(x)
        frag.append(x[3])
        expl.append(x[4])
        per_ion.setdefault(ion, []).append(s)
    if not spec_items:
        return j, [], [], None, 'no_supported_adduct'
    if G['merged']:
        for ion, ss in per_ion.items():
            merged_items.append(tokens([(s[2], s[3]) for s in ss], float(max(s[1] for s in ss)), form, ion, G['ppm']))
    return j, spec_items, merged_items, (len(spec_items), float(np.mean(frag)), float(np.mean(expl)), len(per_ion)), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spectra', required=True)
    ap.add_argument('--formulas', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ppm', type=float, default=20.0)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--max-subsets', type=float, default=4e6)
    ap.add_argument('--no-merged', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    sp = pd.read_parquet(a.spectra)
    fm = pd.read_parquet(a.formulas)
    G.update(fm=list(zip(fm.molecule_id, fm.formula)), ppm=a.ppm, max_subsets=a.max_subsets, merged=not a.no_merged,
             by={k: list(zip(g.adduct, g.precursor_mz, g.ms2_mzs, g.ms2_normalized_intensities)) for k, g in sp.groupby('molecule_id', sort=False)})
    items, owner = [], []                                   # owner: (row index of fm, reading)
    skipped = dict(no_spectra=0, bad_formula=0, too_many_subsets=0, no_supported_adduct=0)
    cov = np.zeros((len(fm), 4), np.float32)                # spectra used, mean fragments, mean explained share, adducts used
    pool = None
    if a.workers > 1:
        from multiprocessing import Pool
        pool = Pool(a.workers)                              # forked before the model exists: workers only featurise
        it = pool.imap(work, range(len(fm)), chunksize=4)
    else:
        it = map(work, range(len(fm)))
    for n, (j, si, mi, c, why) in enumerate(it):
        if why:
            skipped[why] += 1
            continue
        cov[j] = c
        for x in si:
            items.append(x)
            owner.append((j, 0))
        for x in mi:
            items.append(x)
            owner.append((j, 1))
        if n % 500 == 0:
            print(n, 'of', len(fm), 'formula rows |', len(items), 'inputs |', round(time.time() - t0), 's', flush=True)
    if pool is not None:
        pool.close()
    torch.set_num_threads(a.threads)
    model = load_mist_checkpoint(a.ckpt, device=a.device)
    print('checkpoint', a.ckpt, '| dataset', model.dataset_name, '| config', model.model_config, flush=True)
    probs = np.zeros((2, len(fm), 4096), np.float32)
    cnt = np.zeros((2, len(fm)), np.int32)
    with torch.inference_mode():
        for b in range(0, len(items), a.batch):
            bt = {k: v.to(a.device) for k, v in batch_of(items[b:b + a.batch]).items()}
            p, _ = model(bt)
            p = p.float().cpu().numpy()
            for (j, mode), row in zip(owner[b:b + a.batch], p):
                probs[mode, j] += row
                cnt[mode, j] += 1
    ok = cnt[0] > 0
    for mode in (0, 1):
        nz = cnt[mode] > 0
        probs[mode, nz] /= cnt[mode, nz, None]
    np.savez_compressed(a.out, molecule_id=fm.molecule_id.to_numpy().astype('U'), tag=fm.tag.to_numpy().astype('U'), ok=ok,
                        p_spec=probs[0].astype(np.float16), p_merged=probs[1].astype(np.float16), coverage=cov)
    print('formula rows', len(fm), '| with a prediction', int(ok.sum()), '| inputs', len(items), '| skipped', skipped)
    if ok.any():
        print('spectra per molecule mean', float(cov[ok, 0].mean()), '| annotated fragments per spectrum mean', float(cov[ok, 1].mean()),
              '| explained intensity share mean', float(cov[ok, 2].mean()), '| bits on (p>=0.187) mean', float((probs[0][ok] >= 0.187).sum(1).mean()))
    print('MIST_FP_DONE', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
