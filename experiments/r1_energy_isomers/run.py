"""Frozen R1-CE-ISO ranking comparison, one CPU thread and no leaderboard use."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import hashlib
import json
import time
import warnings
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits, threadpool_info
from features import CACHE, HERE, PHASE_NAMES, digest, encode, load_inputs

SEED = 20261029
RUN = Path(os.environ.get('CASMI_RUN_DIR', HERE/'results'))
CS = (0.01, 0.1, 1.0, 10.0)

def stable_sign(key, seed):
    b = hashlib.sha256(f'direction:{seed}:{key}'.encode()).digest()
    return 1.0 if b[0] % 2 else -1.0

def ranks_for(scores, offsets, truth):
    ranks, ties = [], []
    for i, t in enumerate(truth):
        s = scores[offsets[i]:offsets[i+1]]
        assert np.isfinite(s).all()
        other = np.delete(s, t)
        ranks.append(1 + int(np.sum(other >= s[t] - 1e-10)))
        ties.append(int(np.sum(np.abs(other - s[t]) <= 1e-10)))
    return np.asarray(ranks), np.asarray(ties)

def reciprocal(ranks):
    return np.where(ranks <= 25, 1.0 / ranks, 0.0)

def summary(ranks, ties):
    return dict(n=len(ranks), mrr25=float(reciprocal(ranks).mean()),
                top1=float((ranks == 1).mean()), recall25=float((ranks <= 25).mean()),
                truth_tie_fraction=float((ties > 0).mean()), mean_rank=float(ranks.mean()))

def pairwise_fit(x, panel, offsets, truth, train_indices, validation_indices):
    train_rows = np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in train_indices])
    scaler = StandardScaler().fit(x[train_rows])
    z = scaler.transform(x)
    diffs, weights = [], []
    for i in train_indices:
        rows = z[offsets[i]:offsets[i+1]]
        d = rows[truth[i]] - np.delete(rows, truth[i], axis=0)
        diffs.append(d)
        weights.extend([1.0 / len(d)] * len(d))
    d = np.concatenate(diffs)
    xx = np.concatenate([d, -d]); yy = np.r_[np.ones(len(d)), np.zeros(len(d))]
    ww = np.tile(np.asarray(weights), 2)
    best = None; curve = []
    for c in CS:
        model = LogisticRegression(C=c, fit_intercept=False, solver='lbfgs',
                                   max_iter=2000, tol=1e-6, random_state=SEED)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model.fit(xx, yy, sample_weight=ww)
        # Evaluation panels are not read for hyperparameter selection.
        ranks = []
        for i in validation_indices:
            s = z[offsets[i]:offsets[i+1]] @ model.coef_[0]
            ranks.append(1 + int(np.sum(np.delete(s, truth[i]) >= s[truth[i]] - 1e-10)))
        mrr = float(reciprocal(np.asarray(ranks)).mean())
        curve.append(dict(C=c, validation_mrr25=mrr, iterations=int(model.n_iter_[0])))
        if best is None or mrr > best[0] + 1e-12:
            best = (mrr, c, model)
    return scaler, best[2], dict(selected_C=best[1], selection_curve=curve)

def cluster_interval(delta, clusters, seed=SEED):
    """Paired bootstrap: sample scaffold clusters, retain all queries per cluster."""
    unique, inverse = np.unique(clusters, return_inverse=True)
    totals = np.bincount(inverse, weights=delta)
    sizes = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(2000, len(unique)))
    samples = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(delta_mrr25=float(np.mean(delta)), ci95=[float(low), float(high)],
                n_scaffolds=len(unique), n_queries=len(delta), bootstrap_replicates=2000)

def audit_splits(panel):
    sets = {}
    for split in ('train', 'validation', 'evaluation', 'riken_transfer', 'np_diagnostic'):
        rows = [r for r in panel if r['split'] == split]
        sets[split] = {field: {r[field] for r in rows} for field in ('key', 'formula', 'scaffold')}
    for a, b in [('train','validation'), ('train','evaluation'), ('validation','evaluation'),
                 ('train','riken_transfer'), ('train','np_diagnostic'),
                 ('validation','riken_transfer'), ('validation','np_diagnostic')]:
        for field in ('key','formula','scaffold'):
            assert not sets[a][field] & sets[b][field], (a,b,field)
    for b in ('riken_transfer','np_diagnostic'):
        for field in ('key', 'scaffold'):
            assert not sets['evaluation'][field] & sets[b][field]
    # Transfer-to-transfer overlap and evaluation-to-transfer formula overlap are allowed.
    return {s: {f: len(v) for f,v in fields.items()} for s,fields in sets.items()}

def metric_self_checks():
    ranks, ties = ranks_for(np.array([1.,1.,0., -2.,4.,0.]), np.array([0,3,6]), np.array([0,1]))
    assert ranks.tolist() == [2,1] and ties.tolist() == [1,0]
    assert reciprocal(np.array([1,2,25,26])).tolist() == [1.,.5,.04,0.]
    zero = cluster_interval(np.zeros(3), ['a','a','b'])
    assert zero['ci95'] == [0.,0.] and zero['delta_mrr25'] == 0.

def main():
    t0 = time.monotonic(); threadpool_limits(limits=1)
    RUN.mkdir(exist_ok=True, parents=True)
    if (RUN/'metrics.json').exists():
        raise RuntimeError('Do not overwrite a completed evaluation')
    metric_self_checks()
    panel, bank, spectra = load_inputs()
    del bank, spectra
    splits_audit = audit_splits(panel)
    meta = json.loads((CACHE/'features_meta.json').read_text())
    assert digest(CACHE/'features.npz') == meta['features_sha256']
    assert digest(HERE/'features.py') == meta['extractor_sha256']
    assert digest(HERE/'fragment_engine.py') == meta['engine_sha256']
    with np.load(CACHE/'features.npz') as data:
        phase, structure, offsets, truth = [data[k] for k in ('phase','structure','offsets','truth')]
    assert all(row['candidates'][int(truth[i])] == row['key'] for i,row in enumerate(panel))
    splits = np.array([r['split'] for r in panel])
    train = np.flatnonzero(splits == 'train'); val = np.flatnonzero(splits == 'validation')
    arms = ['aggregate', 'unordered', 'ordered', 'random_direction_0', 'random_direction_1', 'random_direction_2']
    models, selection, all_scores = {}, {}, {}
    all_scores['fixed_heuristic'] = phase[:, :, 0].mean(axis=1) + 0.6*phase[:, :, 1].mean(axis=1)
    for arm in arms:
        signs = None; kind = arm
        if arm.startswith('random_direction_'):
            kind = 'random_direction'
            seed = int(arm.rsplit('_',1)[1])
            per_query = [stable_sign(row['key'], seed) for row in panel]
            signs = np.repeat(per_query, np.diff(offsets))
        x, names = encode(phase, structure, kind, signs)
        scaler, model, pick = pairwise_fit(x, panel, offsets, truth, train, val)
        all_scores[arm] = scaler.transform(x) @ model.coef_[0]
        selection[arm] = pick
        models[arm] = dict(features=names, coefficients=model.coef_[0].tolist(),
                           scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist())
        if arm == 'ordered':
            flipped = encode(phase[:, ::-1], structure, 'ordered')[0]
            all_scores['ordered_swapped_inference'] = scaler.transform(flipped) @ model.coef_[0]
            infer_signs = np.repeat([stable_sign(r['key'], 100) for r in panel], np.diff(offsets))
            shuffled = encode(phase, structure, 'ordered', infer_signs)[0]
            all_scores['ordered_random_inference'] = scaler.transform(shuffled) @ model.coef_[0]
        print(f'{arm}: C={pick["selected_C"]}, selection MRR='
              f'{max(p["validation_mrr25"] for p in pick["selection_curve"]):.4f}; '
              f'elapsed {time.monotonic()-t0:.1f}s', flush=True)
    # Persist selections before calculating any held-out metric.
    (RUN/'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    (RUN/'models.json').write_text(json.dumps(models, indent=2), encoding='utf-8')
    ranking = {arm: ranks_for(score, offsets, truth) for arm,score in all_scores.items()}
    metrics = dict(experiment='R1-CE-ISO', oracle_isomer_diagnostic=True,
                   not_leaderboard_estimate=True, seed=SEED, tie_policy='pessimistic, atol 1e-10',
                   split_audit=splits_audit, selection=selection, panels={})
    for split in ('validation','evaluation','riken_transfer','np_diagnostic'):
        ix = np.flatnonzero(splits == split)
        clusters = np.array([panel[i]['scaffold'] for i in ix])
        ss = {a: summary(r[ix], t[ix]) for a,(r,t) in ranking.items()}
        comparisons = {}
        for b in ('aggregate','unordered','random_direction_0','random_direction_1','random_direction_2',
                  'ordered_swapped_inference','ordered_random_inference'):
            delta = reciprocal(ranking['ordered'][0][ix]) - reciprocal(ranking[b][0][ix])
            comparisons['ordered_minus_' + b] = cluster_interval(delta, clusters)
        target_rows = offsets[ix] + truth[ix]
        true_phase = phase[target_rows]
        diagnostics = dict(
            n_scaffolds=len(np.unique(clusters)), candidate_count_mean=float(np.diff(offsets)[ix].mean()),
            true_explained_intensity_low=float(true_phase[:,0,:2].sum(axis=1).mean()),
            true_explained_intensity_high=float(true_phase[:,1,:2].sum(axis=1).mean()),
            true_unique_intensity_low=float(true_phase[:,0,9].mean()),
            true_unique_intensity_high=float(true_phase[:,1,9].mean()),
            gap_ev_median=float(np.median([panel[i]['high']-panel[i]['low'] for i in ix])))
        metrics['panels'][split] = dict(arms=ss, comparisons=comparisons, diagnostics=diagnostics)
        print(split, json.dumps(ss), flush=True)
    primary = metrics['panels']['evaluation']['comparisons']['ordered_minus_unordered']
    e = metrics['panels']['evaluation']['arms']
    beats_random = all(e['ordered']['mrr25'] > e[f'random_direction_{i}']['mrr25'] for i in range(3))
    transfer_positive = all(metrics['panels'][s]['comparisons']['ordered_minus_unordered']['delta_mrr25'] > 0
                            for s in ('riken_transfer','np_diagnostic'))
    metrics['primary'] = primary
    metrics['expansion_gate'] = dict(primary_ci_excludes_zero_positive=primary['ci95'][0]>0,
                                     beats_all_three_random_directions=beats_random,
                                     both_transfer_directions_positive=transfer_positive,
                                     passed=bool(primary['ci95'][0]>0 and beats_random and transfer_positive))
    metrics['elapsed_seconds'] = time.monotonic()-t0
    metrics['hashes'] = dict(run_py=digest(__file__), features_npz=meta['features_sha256'],
                             protocol=digest(HERE/'PROTOCOL.txt'), input_manifest=digest(CACHE/'READY.json'))
    metrics['threadpools'] = threadpool_info()
    assert all(p['num_threads'] == 1 for p in metrics['threadpools'])
    per_query = []
    for i,row in enumerate(panel):
        per_query.append(dict(key=row['key'], split=row['split'], formula=row['formula'],
                              scaffold=row['scaffold'], n_candidates=int(offsets[i+1]-offsets[i]),
                              ranks={a:int(r[i]) for a,(r,t) in ranking.items()},
                              truth_ties={a:int(t[i]) for a,(r,t) in ranking.items()}))
    (RUN/'per_query.json').write_text(json.dumps(per_query, indent=2), encoding='utf-8')
    np.savez_compressed(RUN/'scores.npz', offsets=offsets, truth=truth, **all_scores)
    (RUN/'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding='utf-8')
    (HERE/'LATEST_RESULT.txt').write_text(str(RUN.relative_to(HERE))+'\n', encoding='utf-8')
    print('PRIMARY', json.dumps(primary), flush=True)
    print('EXPANSION GATE', json.dumps(metrics['expansion_gate']), flush=True)
    print(f'COMPLETE {time.monotonic()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    main()
