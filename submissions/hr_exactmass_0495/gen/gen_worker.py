"""GEN-INSERT worker: FRIGID-base samples structures for (formula, fingerprint) rows. Runs in its own process, with
the generator's dependencies on PYTHONPATH and one GPU chosen by CUDA_VISIBLE_DEVICES.

  python gen_worker.py --inp rows.jsonl --out out.jsonl --ckpt DLM.ckpt --len len_trees.npz --src <dir with dlm/>
                       [--n 32] [--batch 32] [--shard 0 --of 1] [--deadline <unix time>]
Input lines: {"molecule_id", "formula", "fp_bits": [on-bit indices of a 4096-bit radius-2 Morgan fingerprint]}.
Same sampler call and settings as the bench this was measured with (experiments/gen_insert_20261123/pod/frigid_gen2.py:
Sampler.unified_conditioned_generation, softmax temperature 1.0, randomness 10.0, min_add_len 2, target lengths drawn
around a token-length model). The length model is the bench's gradient-boosting model exported to plain arrays, so it
does not depend on the scikit-learn version. Structures are identified by the first InChIKey block, checked against
the requested formula and ranked by Tanimoto to the INPUT fingerprint. One JSON line per row, flushed as written; rows
not started by the deadline are left out. Public code used: github.com/coleygroup/FRIGID (sampler) and its checkpoint.
"""
import argparse
import json
import math
import random
import re
import sys
import time
import zlib

import numpy as np

RX = re.compile(r'([A-Z][a-z]?)(\d*)')


def counts(formula):
    d = {}
    for el, n in RX.findall(formula or ''):
        d[el] = d.get(el, 0) + (int(n) if n else 1)
    return d


def predict_len(z, x):
    """Token length from element counts: the exported trees (go left when x <= threshold), baseline + leaf values."""
    total = float(z['baseline'])
    feat, thr, left, right, val, leaf = z['feature'], z['threshold'], z['left'], z['right'], z['value'], z['is_leaf']
    for root in z['roots']:
        i = int(root)
        while not leaf[i]:
            i = int(left[i]) if x[feat[i]] <= thr[i] else int(right[i])
        total += float(val[i])
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--len', required=True)
    ap.add_argument('--src', required=True)
    ap.add_argument('--n', type=int, default=32)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--temp', type=float, default=1.0)
    ap.add_argument('--randomness', type=float, default=10.0)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--of', type=int, default=1)
    ap.add_argument('--deadline', type=float, default=0.0)
    ap.add_argument('--keep', type=int, default=20)
    a = ap.parse_args()
    t_start = time.time()
    sys.path.insert(0, a.src)
    import torch
    if not torch.cuda.is_available():          # never sample on the CPU: leave the rows to a process that has a GPU
        print(json.dumps(dict(event='no_gpu_visible')), flush=True)
        sys.exit(3)
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    from dlm.sampler import Sampler
    sampler = Sampler(a.ckpt)
    z = {k: v for k, v in np.load(a.len).items()}
    feats = [str(f) for f in z['features']]
    sigma = float(z['sigma'])
    rows = [json.loads(l) for l in open(a.inp, encoding='utf-8') if l.strip()]
    rows = [r for i, r in enumerate(rows) if i % a.of == a.shard]
    print(json.dumps(dict(event='loaded', seconds=round(time.time() - t_start, 1), rows=len(rows), cuda=bool(torch.cuda.is_available()),
                          device=str(getattr(sampler.model, 'device', '?')), torch=torch.__version__)), flush=True)
    need = int(math.ceil(a.n / a.batch))
    done = 0
    with open(a.out, 'a', encoding='utf-8') as fh:
        for r in rows:
            if a.deadline and time.time() > a.deadline:
                print(json.dumps(dict(event='deadline', left=len(rows) - done)), flush=True)
                break
            t0 = time.time()
            seed = zlib.crc32(str(r['molecule_id']).encode('utf-8')) & 0x7FFFFFFF
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            on = [int(b) for b in r['fp_bits']]
            fp = np.zeros(4096, np.float32)
            fp[on] = 1.0
            ref = DataStructs.ExplicitBitVect(4096)
            for b in on:
                ref.SetBit(b)
            want = counts(r['formula'])
            mean_len = predict_len(z, [want.get(f, 0) for f in feats])
            seen, err, good, failed = {}, None, 0, 0
            while good < need and failed < 3:
                tl = [int(np.clip(round(rng.normal(mean_len, sigma)), 6, 250)) for _ in range(a.batch)]
                try:
                    gen = sampler.unified_conditioned_generation(formula=r['formula'], fingerprint=fp, num_samples=a.batch, softmax_temp=a.temp,
                                                                 randomness=a.randomness, target_lengths=tl, min_add_len=2)
                except Exception as e:                       # one bad row must not stop the run
                    err = repr(e)[:300]
                    failed += 1
                    continue
                good += 1
                for s in gen or []:
                    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
                    if m is None:
                        continue
                    try:
                        key = Chem.MolToInchiKey(m)[:14]
                    except Exception:
                        continue
                    if not key:
                        continue
                    if key in seen:
                        seen[key][1] += 1
                        continue
                    ok = counts(CalcMolFormula(m).replace('+', '').replace('-', '')) == want
                    seen[key] = [Chem.MolToSmiles(m), 1, float(DataStructs.TanimotoSimilarity(ref, AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=4096))), bool(ok)]
            preds = sorted(([v[0], v[1], round(v[2], 4), v[3], key] for key, v in seen.items()), key=lambda x: (-int(x[3]), -x[2], -x[1]))
            rec = dict(molecule_id=r['molecule_id'], formula=r['formula'], n_bits=len(on), batches=good, batch=a.batch, unique=len(preds),
                       formula_ok=int(sum(p[3] for p in preds)), seconds=round(time.time() - t0, 2), preds=preds[:a.keep])
            if err:
                rec['error'] = err
            fh.write(json.dumps(rec) + '\n')
            fh.flush()
            done += 1
    print(json.dumps(dict(event='end', rows_done=done, rows=len(rows), seconds=round(time.time() - t_start, 1))), flush=True)


if __name__ == '__main__':
    main()
