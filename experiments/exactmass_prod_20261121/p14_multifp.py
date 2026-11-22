"""P14: broad fingerprint table for the union (protocol addendum P14).

Blocks (the public layout of casmi/chem.py): ecfp4 4096, ecfp6 4096, fcfp4 2048, rdk6 2048, ap 2048, tt 2048,
maccs 167.  Kept: every ecfp4 bit (the target of the adopted HR model) + the bits of the other blocks whose
frequency over the union lies in [0.005, 0.995]; zero-padded to a multiple of 8.
Structure form, as in the hybrid table of P2h: official normal form for train structures and for the pool
candidates of the panel gate; original (parsed) form for the rest of the pool. Normalisation is only run where
p0_union_fp.py found that it changes the Morgan fingerprint (results/union_norm_info.parquet): elsewhere the
parsed molecule already is the normal form.

    .venv/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p14_multifp.py [processes]
Output: results/union_fpmulti_packed.npy [N, nbytes] uint8, results/union_fpmulti_layout.json
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
sys.path.insert(0, str(HERE))
import hr_model as HM  # noqa: E402
from p0b_hybrid_fp import gate_candidates  # noqa: E402

LO, HI = 0.005, 0.995


def work(arg):
    smi, normal = arg
    try:
        return HM.raw_multi_fingerprint(smi, normal=normal)
    except Exception:  # noqa: BLE001
        return None


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    t0 = time.time()
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'normalized_smiles', 'in_np_examples'])
    pm = pd.read_parquet(SRC / 'pool_meta.parquet', columns=['key', 'smiles'])
    nT = len(sm)
    smiles = np.concatenate([sm.normalized_smiles.values, pm.smiles.values])
    ukey = np.concatenate([sm.inchikey14.values, pm.key.values])
    n = len(smiles)
    info = pd.read_parquet(OUT / 'union_norm_info.parquet')
    assert len(info) == n
    gate = gate_candidates(sm, ukey)
    in_scope = np.zeros(n, bool)
    in_scope[:nT] = True
    in_scope[gate] = True
    normal = in_scope & info.changed.values          # only where the normal form differs from the parsed one
    print(f'union {n} | train {nT} | gate pool candidates {int((gate >= nT).sum())} | to normalise {int(normal.sum())} '
          f'(expected CPU seconds {info.seconds.values[normal].sum():.0f})', flush=True)
    nb = (HM.MULTI_RAW_BITS + 7) // 8
    raw = np.zeros((n, nb), np.uint8)
    ok = np.zeros(n, bool)
    order = np.argsort(~normal, kind='stable')        # slow ones first, so the pool is busy from the start
    with Pool(procs) as pool:
        for k, r in enumerate(pool.imap(work, [(smiles[i], bool(normal[i])) for i in order], chunksize=500)):
            if r is not None:
                raw[order[k]] = np.packbits(r)
                ok[order[k]] = True
            if (k + 1) % 100000 == 0 or k + 1 == n:
                print(f'{k + 1}/{n} {time.time() - t0:.0f}s', flush=True)
    # bit selection: every ecfp4 bit + informative bits of the other blocks (frequency over the union)
    freq = np.zeros(HM.MULTI_RAW_BITS)
    idx = np.where(ok)[0]
    for s in range(0, len(idx), 20000):
        freq += np.unpackbits(raw[idx[s:s + 20000]], axis=1)[:, :HM.MULTI_RAW_BITS].sum(0)
    freq /= len(idx)
    keep = np.zeros(HM.MULTI_RAW_BITS, bool)
    keep[:4096] = True
    keep[4096:] = (freq[4096:] >= LO) & (freq[4096:] <= HI)
    sel = np.where(keep)[0]
    pad = (-len(sel)) % 8
    out = np.zeros((n, (len(sel) + pad) // 8), np.uint8)
    for s in range(0, n, 20000):
        u = np.unpackbits(raw[s:s + 20000], axis=1)[:, sel]
        if pad:
            u = np.concatenate([u, np.zeros((len(u), pad), np.uint8)], 1)
        out[s:s + 20000] = np.packbits(u, axis=1)
    np.save(OUT / 'union_fpmulti_packed.npy', out)
    per_block, a = {}, 0
    for name, size in HM.MULTI_BLOCKS:
        per_block[name] = dict(raw=size, kept=int(keep[a:a + size].sum()))
        a += size
    # the ecfp4 block must reproduce the table the adopted model was trained on
    old = np.load(OUT / 'union_fp4096h_packed.npy', mmap_mode='r')
    same = float((np.asarray(old[:nT]) == raw[:nT, :512]).all(1).mean())
    same_pool = float((np.asarray(old[nT:nT + 50000]) == raw[nT:nT + 50000, :512]).all(1).mean())
    layout = dict(version='multi_v1', blocks=HM.MULTI_BLOCKS, lo=LO, hi=HI, raw_bits=HM.MULTI_RAW_BITS, selected=sel.tolist(),
                  bits=int(out.shape[1] * 8), pad=int(pad), per_block=per_block, ok=float(ok.mean()),
                  normalised=int(normal.sum()), ecfp4_rows_equal_to_hybrid_table=dict(train=same, pool_first_50000=same_pool),
                  seconds=time.time() - t0)
    (OUT / 'union_fpmulti_layout.json').write_text(json.dumps(layout), encoding='utf-8')
    print({k: v for k, v in layout.items() if k not in ('selected',)}, flush=True)


if __name__ == '__main__':
    main()
