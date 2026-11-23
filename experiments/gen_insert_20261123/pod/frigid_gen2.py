"""GEN-INSERT, pod side: de novo candidates from FRIGID-base given a fingerprint and a formula.

  python frigid_gen2.py --inp in.parquet --out out.jsonl [--n 64] [--batch 32] [--len-model len.joblib] [--shard i --of k]
Same sampler call and settings as experiments/frigid_bench_20261123/pod/frigid_gen.py (softmax temperature 1.0,
randomness 10.0, min_add_len 2). Differences: every unique structure keeps the batches in which it was sampled
([batch index, count] pairs), so smaller sample budgets can be replayed exactly afterwards (first b batches = b x batch
samples); up to 300 structures are kept per row; rows can be split over parallel processes with --shard/--of.
Input columns: molecule_id, variant, formula, fp_bits (on-bit indices of a 4096-bit radius-2 Morgan fingerprint).
Candidates are identified by the first InChIKey block, checked against the requested formula and ranked by Tanimoto to
the INPUT fingerprint (never to an answer: no labels reach the pod). One JSON line per row; restartable.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
REPO = Path('/workspace/frigid/FRIGID')
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO))
RX = re.compile(r'([A-Z][a-z]?)(\d*)')


def counts(formula):
    d = {}
    for el, n in RX.findall(formula or ''):
        d[el] = d.get(el, 0) + (int(n) if n else 1)
    return d


def bits_of(mol):
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ckpt', default='/workspace/frigid/frigid_pretrained_checkpoints/DLM.ckpt')
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--temp', type=float, default=1.0)
    ap.add_argument('--randomness', type=float, default=10.0)
    ap.add_argument('--len-model', default=None)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--of', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    from dlm.sampler import Sampler
    sampler = Sampler(a.ckpt)
    lm = None
    if a.len_model:
        import joblib
        lm = joblib.load(a.len_model)                      # dict(model=..., features=[...], sigma=float)
    df = pd.read_parquet(a.inp)
    df = df.iloc[[i for i in range(len(df)) if i % a.of == a.shard]]
    if a.limit:
        df = df.iloc[:a.limit]
    done = set()
    out = Path(a.out)
    if out.exists():
        for l in out.read_text().splitlines():
            try:
                j = json.loads(l)
                done.add((j['molecule_id'], j['variant']))
            except Exception:
                pass
    rng = np.random.default_rng(1000 + a.shard)
    need = int(np.ceil(a.n / a.batch))
    t_all = time.time()
    with open(out, 'a') as fh:
        for k, r in enumerate(df.itertuples(index=False)):
            if (r.molecule_id, r.variant) in done:
                continue
            t0 = time.time()
            fp = np.zeros(4096, np.float32)
            on = [int(b) for b in r.fp_bits]
            fp[on] = 1.0
            ref = DataStructs.ExplicitBitVect(4096)
            for b in on:
                ref.SetBit(b)
            want = counts(r.formula)
            mean_len = None
            if lm is not None:
                mean_len = float(lm['model'].predict([[want.get(f, 0) for f in lm['features']]])[0])
            seen, err, good, failed = {}, None, 0, 0
            while good < need and failed < 3:
                tl = None
                if mean_len is not None:
                    tl = [int(np.clip(round(rng.normal(mean_len, lm['sigma'])), 6, 250)) for _ in range(a.batch)]
                try:
                    gen = sampler.unified_conditioned_generation(formula=r.formula, fingerprint=fp, num_samples=a.batch, softmax_temp=a.temp,
                                                                 randomness=a.randomness, target_lengths=tl, min_add_len=2)
                except Exception as e:                       # one bad molecule must not stop the run
                    err = repr(e)[:300]
                    failed += 1
                    continue
                b = good
                good += 1
                for s in gen or []:
                    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
                    if m is None:
                        continue
                    try:
                        key = Chem.MolToInchiKey(m)[:14]
                    except Exception:
                        continue
                    if key in seen:
                        v = seen[key]
                        v[1] += 1
                        if v[4] and v[4][-1][0] == b:
                            v[4][-1][1] += 1
                        else:
                            v[4].append([b, 1])
                        continue
                    ok = counts(CalcMolFormula(m).replace('+', '').replace('-', '')) == want
                    seen[key] = [Chem.MolToSmiles(m), 1, float(DataStructs.TanimotoSimilarity(ref, bits_of(m))), bool(ok), [[b, 1]]]
            preds = sorted(([v[0], v[1], round(v[2], 4), v[3], key, v[4]] for key, v in seen.items()), key=lambda x: (-int(x[3]), -x[2], -x[1]))
            rec = dict(molecule_id=r.molecule_id, variant=r.variant, formula=r.formula, n_bits=len(on), batches=good, batch=a.batch, unique=len(preds),
                       formula_ok=int(sum(p[3] for p in preds)), seconds=round(time.time() - t0, 2), preds=preds[:300])
            if err:
                rec['error'] = err
            fh.write(json.dumps(rec) + '\n')
            fh.flush()
            if k % 20 == 0:
                print(k, 'of', len(df), 'rows |', round(time.time() - t_all), 's | last', rec['seconds'], 's unique', rec['unique'], 'formula ok', rec['formula_ok'], flush=True)
    print('GEN_DONE', round(time.time() - t_all), 's', flush=True)


if __name__ == '__main__':
    main()
