"""P7 (exploratory): can the HR model recover answers that the public pipeline retrieved but left OUTSIDE its
final 25?  R10 exports hold, per molecule, the label-free union of the pipeline's candidate lists (main engine,
pre-fusion, Engine 2, PubChem channel; 50-90 structures) next to the final 25.

Step 1 (cached): official normal form of every context structure -> InChIKey14 + 4096-bit fingerprint.
Step 2: HR scores of every context candidate (ensemble of the given models).
Step 3: where is the answer (final list / context only / nowhere) and how does HR rank it;
        simulated tail rescue: the k best HR candidates from outside the list take the last k places.

    .cache/casmi-gpu/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p7_r10_context.py MODEL [MODEL ...]
Output: results/r10_context_keys.parquet (cache), results/p7_r10_context_<tag>.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
R10 = HERE.parent / 'r10_r8_confirmation_0479_gpu'
sys.path.insert(0, str(HERE))
import hr_model as HM  # noqa: E402
import rankfuse as RF  # noqa: E402


def key_and_fp(smiles):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    m = HM.normal_mol(smiles)
    if m is None:
        return smiles, None, None
    try:
        ik = Chem.MolToInchiKey(m)[:14]
    except Exception:  # noqa: BLE001
        ik = None
    a = np.zeros(4096, np.uint8)
    a[list(rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096).GetFingerprint(m).GetOnBits())] = 1
    return smiles, ik, np.packbits(a).tobytes()


def main():
    t0 = time.time()
    names = sys.argv[1:]
    tag = '+'.join(names)
    ctx = json.load(open(R10 / 'output' / 'r10_candidate_context.json'))
    ev = pd.read_parquet(R10 / 'output' / 'neural_candidate_features.parquet')
    q = pd.read_parquet(R10 / 'cache' / 'pre_full_msg_queries.parquet')
    labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
    final = {m: g.sort_values('baseline_rank', kind='stable').smiles.tolist() for m, g in ev.groupby('molecule_id', sort=False)}
    uniq = list(dict.fromkeys(s for m in ctx for s in list(final[m]) + list(ctx[m])))
    cache = OUT / 'r10_context_keys.parquet'
    if cache.is_file():
        kf = pd.read_parquet(cache)
    else:
        with Pool(8) as pool:
            res = pool.map(key_and_fp, uniq, chunksize=50)
        kf = pd.DataFrame(res, columns=['smiles', 'key', 'fp'])
        kf.to_parquet(cache)
    print('context structures', len(uniq), 'with key', int(kf.key.notna().sum()), f'[{time.time() - t0:.0f}s]', flush=True)
    key_of = dict(zip(kf.smiles, kf.key))
    fp_of = {s: np.frombuffer(f, np.uint8) for s, f in zip(kf.smiles, kf.fp) if f is not None}
    dev = os.environ.get('HR_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
    models = [HM.load_model(OUT / f'{n}.pt', dev) for n in names]
    rows_of = {m: g.to_dict('records') for m, g in q.groupby('molecule_id', sort=False)}
    per = []
    for mid in ctx:
        truth = labels[mid]['key']
        fin = final[mid]
        cand = list(dict.fromkeys(fin + [s for s in ctx[mid] if s in fp_of]))
        # one representative per metric identity, keeping the first (the final list comes first)
        seen, keep = set(), []
        for s in cand:
            k = key_of.get(s)
            if k is None or k in seen:
                continue
            seen.add(k)
            keep.append(s)
        f = np.stack([np.unpackbits(fp_of[s]) for s in keep])
        sc = HM.molecule_scores(models, rows_of[mid], f, None, dev)
        keys = [key_of[s] for s in keep]
        in_final = np.array([s in set(fin) for s in keep])
        fin_keys = [key_of.get(s) for s in fin]
        base_rank = fin_keys.index(truth) + 1 if truth in fin_keys else 0
        t_idx = keys.index(truth) if truth in keys else None
        hr_rank_all = int((sc > sc[t_idx]).sum()) + 1 if t_idx is not None else 0
        outs = np.flatnonzero(~in_final)
        hr_rank_out = int((sc[outs] > sc[t_idx]).sum()) + 1 if (t_idx is not None and not in_final[t_idx]) else 0
        rec = dict(molecule_id=mid, split=labels[mid]['split'], n_context=len(keep), n_outside=int(len(outs)),
                   base_rank=base_rank, in_context=t_idx is not None, hr_rank_all=hr_rank_all, hr_rank_outside=hr_rank_out)
        # tail rescue: best k outsiders by HR replace the last k places of the list (order by HR among the swapped block)
        order_out = outs[np.argsort(-sc[outs], kind='stable')]
        for k in (1, 2, 3, 5):
            new = [key_of.get(s) for s in fin[:max(0, len(fin) - k)]] + [keys[i] for i in order_out[:k]]
            new = new[:25]
            r = new.index(truth) + 1 if truth in new else 0
            rec[f'rescue{k}_rank'] = r
        per.append(rec)
    d = pd.DataFrame(per)
    d.to_csv(OUT / f'p7_r10_context_{tag}.csv', index=False)
    rr = lambda r: np.where((r > 0) & (r <= 25), 1 / np.maximum(r, 1), 0.0)  # noqa: E731
    res = {'n': len(d), 'answer_in_final': int((d.base_rank > 0).sum()),
           'answer_in_context_only': int(((d.base_rank == 0) & d.in_context).sum()),
           'answer_nowhere': int((~d.in_context).sum()), 'mean_context': float(d.n_context.mean())}
    co = d[(d.base_rank == 0) & d.in_context]
    res['context_only_hr_rank_outside'] = {f'<= {k}': int((co.hr_rank_outside <= k).sum()) for k in (1, 2, 3, 5, 10)}
    res['context_only_hr_rank_all'] = {f'<= {k}': int((co.hr_rank_all <= k).sum()) for k in (1, 3, 5, 10, 25)}
    base = rr(d.base_rank.values)
    for k in (1, 2, 3, 5):
        new = rr(d[f'rescue{k}_rank'].values)
        m, ci = RF.paired_ci(new - base)
        res[f'tail_rescue_{k}'] = dict(delta_mrr=m, ci95=ci, gained=int(((d.base_rank == 0) & (d[f'rescue{k}_rank'] > 0)).sum()),
                                       lost=int(((d.base_rank > 0) & (d[f'rescue{k}_rank'] == 0)).sum()))
    print(json.dumps(res, indent=1))
    (OUT / f'p7_r10_context_{tag}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
