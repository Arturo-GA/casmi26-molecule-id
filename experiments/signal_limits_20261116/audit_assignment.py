"""Optional predeclared normalized many-to-one audit, within total 600 s."""
import json
import time
from pathlib import Path
import run as pilot
import numpy as np
import pandas as pd

START = time.monotonic()
OUT, IDX, R10 = pilot.OUT, pilot.IDX, pilot.R10
summary = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
allowance = 1190.0 - summary['seconds']
if allowance < 3:
    raise SystemExit('Audit deferred: insufficient time in cumulative CPU budget')
candidates = json.loads((OUT / 'candidate_scores.json').read_text(encoding='utf-8'))
manifest = json.loads((OUT / 'MANIFEST.json').read_text(encoding='utf-8'))
old_predictions = json.loads((OUT / 'predictions.json').read_text(encoding='utf-8'))
X = {n: np.load(IDX / f'{n}.npy', mmap_mode='r') for n in ('prec', 'mode', 'ident', 'mz', 'w')}
order = np.argsort(X['ident'], kind='stable')
sorted_ids = X['ident'][order]
query_table = pd.read_parquet(R10 / 'queries.parquet')
qspecs = {}
for mid, rows in query_table[query_table.molecule_id.isin(candidates)].groupby('molecule_id'):
    views = []
    for r in rows.itertuples():
        mz, it = np.asarray(r.ms2_mzs), np.asarray(r.ms2_normalized_intensities)
        keep = (mz < r.precursor_mz - 0.5) & (it >= 0.01)
        mz, it = mz[keep], it[keep]
        top = np.argsort(-it)[:16]
        if len(top):
            w = np.sqrt(it[top]); w /= np.linalg.norm(w)
            qm = mz[top].astype(np.float32).astype(float)
            qw = w.astype(np.float32).astype(float); qw /= np.linalg.norm(qw)
            views.append((qm, qw, float(np.float32(r.precursor_mz)), 1 if r.ionization_mode == 'positive' else -1))
    qspecs[mid] = views
cache, predictions, all_scores = {}, {}, {}
for mid, cc in candidates.items():
    values = {}
    for c in cc:
        best = 0.0
        for ident in c['parent_idents']:
            if time.monotonic() - START > allowance:
                raise RuntimeError('Cumulative budget guard; audit incomplete, no label join')
            cache_key = (mid, ident)
            if cache_key not in cache:
                rows = order[np.searchsorted(sorted_ids, ident):np.searchsorted(sorted_ids, ident, side='right')]
                score = 0.0
                for qm, qw, qp, mode in qspecs[mid]:
                    rr = rows[X['mode'][rows] == mode]
                    if not len(rr):
                        continue
                    rm = np.asarray(X['mz'][rr], dtype=np.float32).astype(float)
                    rw = np.asarray(X['w'][rr], dtype=np.float32).astype(float)
                    rw[(rm <= 0) | (rw <= 0)] = 0
                    norm = np.linalg.norm(rw, axis=1)
                    rw /= np.maximum(norm, 1e-30)[:, None]
                    rp = np.asarray(X['prec'][rr], dtype=float)
                    mask = ((np.abs(qm[None, :, None] - rm[:, None, :]) <= 0.01) |
                            (np.abs(qm[None, :, None] - (rm[:, None, :] + qp - rp[:, None, None])) <= 0.01)) & (rm[:, None, :] > 0)
                    scores = np.where(mask, qw[None, :, None] * rw[:, None, :], 0).max(axis=2).sum(axis=1)
                    score = max(score, float(scores.max()))
                cache[cache_key] = score
            best = max(best, cache[cache_key])
        values[c['key']] = best
    ll = sorted(cc, key=lambda c: (-values[c['key']], round(c['ppm'], 4), c['key']))
    predictions[mid] = dict(ranking=[c['key'] for c in ll], slots25=[c['key'] for c in ll[:25]] + [None] * max(0, 25 - len(ll)))
    all_scores[mid] = values
p = pilot.save('normalized_many_to_one_predictions.json', predictions)
s = pilot.save('normalized_many_to_one_scores.json', all_scores)
pilot.save('NORMALIZED_AUDIT_FREEZE.json', dict(predictions_sha256=pilot.sha(p), scores_sha256=pilot.sha(s),
    protocol_sha256=pilot.sha(pilot.HERE / 'AUDIT_ASSIGNMENT_PROTOCOL.txt'), code_sha256=pilot.sha(__file__),
    continuation_sha256=pilot.sha(pilot.HERE / 'AUDIT_TECHNICAL_CONTINUATION.txt'),
    label_association_loaded=False, seconds_before_label_join=time.monotonic() - START))
labels = {x['molecule_id']: x['key'] for x in json.loads((R10 / 'labels.json').read_text(encoding='utf-8'))}
ranks = {}
for mid, pred in predictions.items():
    ranks[mid] = pred['ranking'].index(labels[mid]) + 1 if labels[mid] in pred['ranking'] else 0
result = dict(status='COMPLETE', seconds=round(time.monotonic() - START, 3),
    primary_plus_audit_seconds=round(summary['seconds'] + time.monotonic() - START, 3),
    first_attempt_cpu_seconds=600.609375,
    normalized_many_to_one={g: pilot.metrics(ranks, mids) for g, mids in manifest['panel_groups'].items()},
    changed_queries_vs_raw_many_to_one=sum(predictions[m]['ranking'] != old_predictions[m]['many_to_one']['ranking'] for m in candidates),
    peak_observed_rss_mib=round(pilot.PROCESS.memory_info().rss / 1024**2, 2),
    normalized_many_to_one_above_one=sum(v > 1 for vv in all_scores.values() for v in vv.values()),
    max_normalized_many_to_one=max(v for vv in all_scores.values() for v in vv.values()))
pilot.save('normalized_assignment_audit.json', result)
print(json.dumps(result, ensure_ascii=False), flush=True)
