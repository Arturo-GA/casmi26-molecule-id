"""FRIGID-BENCH / MIST, parity control: does OUR featurisation from the raw spectrum reproduce the inputs the public
checkpoints were trained with, and do the checkpoints reach their published level on their own test folds?

  python mist_parity.py msg 1500        (MassSpecGym test fold, one spectrum per row)
  python mist_parity.py canopus 0       (NPLIB1 test fold, all collision blocks merged; 0 = every row)
Compares, row by row of the public compact cache: the set of fragment formulas, the intensities, and the model output
(Tanimoto of bits with p >= 0.187 against the cache fingerprint) for the cache tokens and for our tokens.
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, '/workspace/mist')
import mist_fp as F  # noqa: E402  (tokens, batch_of; also puts the repository on the path)
from mist import utils as U  # noqa: E402
from mist.models.checkpoint import load_mist_checkpoint  # noqa: E402

R = Path('/workspace/mist/ref')


def parse_ms(text):
    blocks, cur = [], None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('>'):
            cur = None
            if line.startswith('>collision') or line.startswith('>ms2'):
                cur = []
                blocks.append(cur)
            continue
        if cur is not None:
            p = line.split()
            cur.append((float(p[0]), float(p[1])))
    return [np.asarray(b, np.float64) for b in blocks if b]


def tani(a, b):
    return (a & b).sum(1) / np.maximum((a | b).sum(1), 1)


def run(model, items):
    out = []
    with torch.inference_mode():
        for b in range(0, len(items), 256):
            p, _ = model(F.batch_of(items[b:b + 256]))
            out.append(p.float().numpy())
    return np.concatenate(out)


def main():
    name, n = sys.argv[1], int(sys.argv[2])
    torch.set_num_threads(48)
    full = 'msg_all' if name == 'msg' else 'canopus_all'
    c = R / f'x_{name}_compact' / 'data' / 'compact' / name / 'test' / 'part_00000'
    A = {k: np.load(c / f'{k}.npy') for k in ('form_vec', 'intens', 'ion_vec', 'peak_type', 'lengths', 'names', 'fingerprints')}
    T = np.unpackbits(A['fingerprints'], axis=1, bitorder='little').astype(bool)
    idx = np.arange(len(A['names']))
    if n and n < len(idx):
        idx = np.random.default_rng(0).choice(idx, n, replace=False)
    d = R / f'x_{full}' / 'data' / full
    lab = pd.read_csv(d / 'labels.tsv', sep='\t').set_index('spec')
    model = load_mist_checkpoint(f'/workspace/mist/ckpt/mist_{name}_aug.ckpt')
    cache_items = []
    for i in idx:
        k = int(A['lengths'][i])
        cache_items.append((A['form_vec'][i, :k].astype(np.float32), A['intens'][i, :k].astype(np.float32), int(A['ion_vec'][i, 0]), k - 1, 0.0))
    assert all(A['peak_type'][i, int(A['lengths'][i]) - 1] == 3 for i in idx)
    p_cache = run(model, cache_items)
    t_cache = tani(p_cache >= 0.187, T[idx])
    print(f'{name}: rows {len(idx)} | checkpoint on the public cache: Tanimoto(p>=0.187) {t_cache.mean():.4f} | bits on {np.mean((p_cache >= 0.187).sum(1)):.1f} vs true {T[idx].sum(1).mean():.1f}')
    with h5py.File(d / 'spec_files.hdf5', 'r') as h:
        raw = {}
        for i in idx:
            spec = str(A['names'][i]).split('_collision')[0]
            v = h[spec + '.ms'][()]
            v = v[0] if isinstance(v, np.ndarray) else v
            raw[i] = (spec, parse_ms(v.decode() if isinstance(v, bytes) else str(v)))
    for ppm in (20.0, 15.0, 10.0):
        mine, same_set, same_len, dint, ion_ok = [], 0, 0, [], 0
        for i, ci in zip(idx, cache_items):
            spec, blocks = raw[i]
            r = lab.loc[spec]
            x = F.tokens([(b[:, 0], b[:, 1]) for b in blocks], float(r.precursor), U.standardize_form(r.formula), U.standardize_adduct(r.ionization), ppm)
            mine.append(x)
            a = sorted(map(tuple, ci[0][:-1].astype(int).tolist()))
            b = sorted(map(tuple, x[0][:-1].astype(int).tolist()))
            same_len += len(a) == len(b)
            ion_ok += ci[2] == x[2]
            if a == b:
                same_set += 1
                if len(a):
                    dint.append(float(np.abs(np.sort(ci[1][:-1]) - np.sort(x[1][:-1])).max()))
        p_mine = run(model, mine)
        t_mine = tani(p_mine >= 0.187, T[idx])
        print(f'  ours at {ppm:.0f} ppm: same fragment formulas {same_set / len(idx):.1%} | same count {same_len / len(idx):.1%} | adduct index equal {ion_ok / len(idx):.1%} '
              f'| max intensity gap (median / p99) {np.median(dint):.4f} / {np.quantile(dint, 0.99):.4f} | Tanimoto {t_mine.mean():.4f} | mean abs probability gap {np.abs(p_mine - p_cache).mean():.5f} '
              f'| rows with identical bits {np.mean(((p_mine >= 0.187) == (p_cache >= 0.187)).all(1)):.1%}')
    print('MIST_PARITY_DONE', name)


if __name__ == '__main__':
    main()
