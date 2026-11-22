"""EPRIOR stage: re-order ranks 2-25 of every answer list by the likelihood of the molecule's acquisition profile.

For each molecule with usable spectra: observables from its spectra (precursor survival and yield across
20/40/60 eV, entropy/depth/number of fragments, absolute intensity, ratios between adducts), forward-model
prediction for every listed candidate (official normal form; candidates not finished within the time budget use
the parsed form), group log-likelihoods, and the new order  -gamma*ln(rank) + sum lam[g]*ll[g]  (stable; with
keep1 the leader never moves). Lists of molecules without usable observables are written unchanged.

usage: python ep_stage.py <model_dir> <submission_in.csv> <queries.parquet> <submission_out.csv>
                          [device] [feature_seconds] [procs] [keep1 0|1] [gamma] [lam_json]
"""
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ep_model as EP  # noqa: E402


def _task(s):
    return s, EP.smiles_features(s, normal=True)


def features_with_deadline(smiles, seconds, procs):
    out, t0 = {}, time.time()
    pool = multiprocessing.Pool(procs)
    try:
        it = pool.imap_unordered(_task, smiles, chunksize=1)
        while len(out) < len(smiles):
            left = seconds - (time.time() - t0)
            if left <= 0:
                break
            try:
                s, f = it.next(timeout=left)
            except (multiprocessing.TimeoutError, StopIteration):
                break
            out[s] = f
    finally:
        pool.terminate()
        pool.join()
    late = [s for s in smiles if s not in out]
    for s in late:
        out[s] = EP.smiles_features(s, normal=False)
    return out, len(late)


def main(model_dir, sub_in, queries, sub_out, device='cuda', seconds='600', procs='4', keep1='1', gamma=None, lam=None):
    t0 = time.time()
    torch.set_num_threads(4)
    path = sorted(Path(model_dir).rglob('eprior.pt'))[0]
    cfg = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    gamma = float(gamma) if gamma not in (None, '') else float(cfg['gamma'])
    lam = json.loads(lam) if lam not in (None, '') else dict(cfg['lam'])
    keep1 = bool(int(keep1))
    sub = pd.read_csv(sub_in, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles']
    q = pd.read_parquet(queries)
    q['molecule_id'] = q.molecule_id.astype(str)
    tab = EP.spectra_table(q, 'molecule_id')
    obs = EP.observables(tab, 'molecule_id') if len(tab) else pd.DataFrame(columns=EP.TARGETS)
    used = [t for g in EP.GROUPS for t in EP.GROUPS[g]
            if lam.get('ABS' if g.startswith('ABS') else g, 0)]
    lists = {m: s.split(';') for m, s in zip(sub.molecule_id, sub.smiles)}
    active = [m for m in sub.molecule_id if m in obs.index and len(lists[m]) >= 3 and obs.loc[m, used].notna().any()]
    uniq = list(dict.fromkeys(s for m in active for s in lists[m]))
    feats, late = features_with_deadline(uniq, float(seconds), int(procs)) if uniq else ({}, 0)
    ok = [s for s in uniq if feats[s] is not None]
    print('EPRIOR FEATURES', len(uniq), 'structures,', late, 'on the parsed form,', len(uniq) - len(ok), 'unparsable',
          f'{time.time() - t0:.0f}s', flush=True)
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
    net, _ = EP.load(path, device)
    pred = {}
    if ok:
        X = EP.design(np.stack([feats[s][1] for s in ok]), np.unpackbits(np.stack([feats[s][0] for s in ok]), axis=1), cfg)
        P = EP.predict(net, X, device)
        pred = {s: P[i] for i, s in enumerate(ok)}
    changed = rank2 = moved = lead = 0
    rows = []
    for m, text in zip(sub.molecule_id, sub.smiles):
        cur = lists[m]
        new = cur
        if m in active and all(s in pred for s in cur):
            ll = EP.loglik(obs.loc[m].values, np.stack([pred[s] for s in cur]), cfg)
            order = EP.rerank(len(cur), ll, gamma, lam, keep1)
            new = [cur[i] for i in order]
            changed += new != cur
            rank2 += len(cur) > 1 and new[1] != cur[1]
            lead += new[0] != cur[0]
            moved += sum(a != b for a, b in zip(new, cur))
        assert sorted(new) == sorted(cur) and len(set(new)) == len(new)
        rows.append((m, ';'.join(new)))
    out = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
    assert out.molecule_id.tolist() == sub.molecule_id.tolist()
    out.to_csv(sub_out, index=False)
    obs_a = obs.loc[active] if active else obs
    rep = dict(applied=True, molecules=int(len(sub)), with_spectra=int(len(obs)), active=int(len(active)),
               lists_changed=int(changed), rank2_changed=int(rank2), leader_changed=int(lead),
               mean_positions_changed=float(moved / max(len(active), 1)), structures=int(len(uniq)), parsed_form=int(late),
               unparsable=int(len(uniq) - len(ok)), gamma=gamma, lam=lam, keep1=keep1,
               observed_fraction={g: float(obs_a[EP.GROUPS[g]].notna().any(axis=1).mean()) if len(obs_a) else 0.0
                                  for g in ('ABS_MH', 'ABS_MmH', 'RATIO', 'ENERGY', 'SHAPE')},
               model=path.name, seconds=time.time() - t0)
    Path(str(sub_out) + '.report.json').write_text(json.dumps(rep, indent=1))
    print('EPRIOR DONE', json.dumps({k: rep[k] for k in ('active', 'lists_changed', 'rank2_changed', 'mean_positions_changed', 'seconds')}),
          flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
