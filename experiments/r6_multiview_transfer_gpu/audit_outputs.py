"""Audit frozen R6 outputs on one CPU thread; no inference or model selection."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
INPUT = HERE / 'upload'
OUT = HERE / 'remote_output'
ARMS = ('late', 'joint', 'consistent')
SEEDS = (8601, 8602, 8603)

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def rr(ranks):
    return np.where(ranks <= 25, 1. / ranks, 0.)

def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)

def interval(diff, rows, source_weighted=False):
    # Group identities connected by either formula or scaffold, across sources.
    parents = list(range(len(rows)))
    seen = {}
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    for i, row in enumerate(rows):
        for field in ('formula', 'scaffold'):
            key = field, row[field]
            if key in seen:
                parents[root(i)] = root(seen[key])
            else:
                seen[key] = i
    _, labels = np.unique([root(i) for i in range(len(rows))], return_inverse=True)
    n_groups = int(labels.max()) + 1
    sources = sorted({r['source'] for r in rows}) if source_weighted else ['all']
    sums, counts, means = [], [], []
    for source in sources:
        mask = np.array([source == 'all' or r['source'] == source for r in rows])
        sums.append(np.bincount(labels[mask], weights=diff[:, mask].mean(0), minlength=n_groups))
        counts.append(np.bincount(labels[mask], minlength=n_groups))
        means.append(diff[:, mask].mean(1))
    sums, counts, means = map(np.stack, (sums, counts, means))
    rng = np.random.default_rng(20261029)
    samples = []
    while sum(len(x) for x in samples) < 2000:
        weights = rng.poisson(1., (2200, n_groups))
        denominator = weights @ counts.T
        valid = (denominator > 0).all(1)
        samples.append(((weights[valid] @ sums.T) / denominator[valid]).mean(1))
    samples = np.concatenate(samples)[:2000]
    return dict(delta_mrr25=float(means.mean()), ci95=np.quantile(samples, [.025, .975]).tolist(),
                per_seed_delta=means.mean(0).tolist(), n=len(rows), dependency_groups=n_groups,
                per_source_delta={s: float(x.mean()) for s, x in zip(sources, means)})

def main():
    metrics, manifest = read(OUT / 'metrics.json'), read(INPUT / 'input_manifest.json')
    identity = read(OUT / 'run_identity.json')
    assert metrics['status'] == 'COMPLETE'
    assert read(OUT / 'preflight_cuda_0.json')['status'] == 'PASS'
    assert not list(OUT.glob('failure*.json'))
    assert digest(HERE / 'kernel.py') == metrics['kernel_sha256'] == identity['kernel_sha256']
    assert digest(INPUT / 'input_manifest.json') == metrics['input_manifest_sha256'] == identity['input_manifest_sha256']
    for name, expected in manifest['files'].items():
        assert digest(INPUT / name) == expected, name
    assert not metrics['oracle_formula'] and not metrics['force_true_candidate']
    panel = read(INPUT / 'panel.json')
    assert Counter(r['split'] for r in panel) == manifest['counts']
    assert len({r['key'] for r in panel}) == len(panel)
    ids = np.array([i for i, r in enumerate(panel) if r['split'] not in ('train', 'validation')])
    rows = [panel[i] for i in ids]
    assert read(OUT / 'evaluation_ids.json') == rows
    split_audit = {}
    for left in ('train', 'validation'):
        for right in sorted(manifest['counts']):
            if left == right or (left == 'validation' and right == 'train'):
                continue
            result = {}
            for field in ('key', 'formula', 'scaffold'):
                overlap = {r[field] for r in panel if r['split'] == left} & {r[field] for r in panel if r['split'] == right}
                result[field] = len(overlap)
                assert not overlap, (left, right, field)
            split_audit[left + '/' + right] = result
    with np.load(INPUT / 'arrays.npz') as a:
        input_offsets = a['offsets']; truth = a['truth'][ids]; hard = a['hard'][ids]
        candidate_ids = a['cand_ids']; query_mol = a['query_mol'][ids]
        assert input_offsets.dtype == a['truth'].dtype == np.int64
    counts = np.diff(input_offsets)[ids]
    offsets = np.r_[0, counts.cumsum()]
    candidates = np.concatenate([candidate_ids[input_offsets[i]:input_offsets[i+1]] for i in ids])
    for i, row in enumerate(rows):
        pool = candidates[offsets[i]:offsets[i+1]]
        assert len(pool) == row['candidate_count'] == len(np.unique(pool))
        assert row['retrieval_hit'] == bool(truth[i] >= 0)
        if truth[i] >= 0:
            assert pool[truth[i]] == query_mol[i]
    ranks = {arm: {mode: [] for mode in ('multi', 'single')} for arm in ARMS}
    molecules = read(INPUT / 'molecules.json')
    molecular_formulas = np.array([r['formula'] for r in molecules])
    query_formulas = np.array([r['formula'] for r in rows])
    formula_diagnostics = {a: dict(oracle_ranks=[], top1_wrong=[], wrong_same_formula=[]) for a in ARMS}
    training = []
    checked_ranks = checked_scores = 0
    end_training = read(OUT / 'training_complete.json')['updated_unix']
    assert read(OUT / 'training_complete.json')['models'] == 9
    for arm in ARMS:
        for seed in SEEDS:
            name = f'{arm}_{seed}'
            selection = read(OUT / f'selection_{name}.json')
            history = read(OUT / f'history_{name}.json')
            assert selection in metrics['selection']
            assert selection['epochs_run'] == len(history)
            assert [r['epoch'] for r in history] == list(range(1, len(history) + 1))
            best = max(history, key=lambda r: r['validation_mrr25'])
            assert best['epoch'] == selection['best_epoch']
            close(best['validation_mrr25'], selection['validation_mrr25'])
            assert np.isfinite([[r['loss'], r['validation_mrr25'], r['amp_scale']] for r in history]).all()
            assert history[-1]['overflows'] == selection['overflows']
            progress = read(OUT / f'progress_{name}.json')
            assert progress['stage'] == 'TRAINING_COMPLETE' and progress['updated_unix'] <= end_training
            with np.load(OUT / f'evaluation_{name}.npz') as result:
                np.testing.assert_array_equal(result['ids'], ids)
                for mode in ('multi', 'single'):
                    scores = result[mode + '_scores']
                    assert len(scores) == offsets[-1] and np.isfinite(scores).all()
                    actual = []
                    for i, t in enumerate(truth):
                        s = scores[offsets[i]:offsets[i+1]]
                        actual.append(1 + int(np.sum(np.delete(s, t) >= s[t] - 1e-6)) if t >= 0 else 10**9)
                    actual = np.array(actual)
                    np.testing.assert_array_equal(actual, result[mode + '_ranks'])
                    ranks[arm][mode].append(actual)
                    checked_ranks += len(actual); checked_scores += len(scores)
                    if mode == 'multi':
                        oracle, wrong, same_formula = [], [], []
                        for i, t in enumerate(truth):
                            pool = candidates[offsets[i]:offsets[i+1]]
                            s = scores[offsets[i]:offsets[i+1]]
                            winner = int(np.argmax(s))
                            correct_formula = molecular_formulas[pool] == query_formulas[i]
                            if t >= 0:
                                assert correct_formula[t]
                                competitors = correct_formula.copy(); competitors[t] = False
                                oracle.append(1 + int(np.sum(s[competitors] >= s[t] - 1e-6)))
                            else:
                                oracle.append(10**9)
                            wrong.append(winner != t)
                            same_formula.append(winner != t and bool(correct_formula[winner]))
                        for key, v in [('oracle_ranks', oracle), ('top1_wrong', wrong), ('wrong_same_formula', same_formula)]:
                            formula_diagnostics[arm][key].append(v)
            training.append(dict(**selection, last_validation_mrr25=history[-1]['validation_mrr25'],
                first_validation_mrr25=history[0]['validation_mrr25'],
                last_train_loss=history[-1]['loss'], summed_epoch_seconds=sum(r['seconds'] for r in history)))
    ranks = {a: {m: np.stack(v) for m, v in modes.items()} for a, modes in ranks.items()}
    values = {a: {m: rr(v) for m, v in modes.items()} for a, modes in ranks.items()}
    source = np.array([r['source'] for r in rows]); views = np.array([r['n_views'] for r in rows])
    enveda = np.array([r['split'] == 'evaluation' for r in rows])
    for arm in ARMS:
        np.testing.assert_array_equal(ranks[arm]['multi'][:, views == 1], ranks[arm]['single'][:, views == 1])
    primary = (~enveda) & (views >= 2) & np.isin(source, manifest['primary_sources'])
    masks = dict(enveda_new=enveda, ood_all=~enveda, ood_primary_multiview=primary,
                 multi_adduct=np.array([r['has_multi_adduct'] for r in rows]),
                 both_polarities=np.array([r['has_both_polarities'] for r in rows]), hard=hard)
    for s in manifest['primary_sources']:
        masks['ood_' + s] = source == s
        masks['ood_' + s + '_multiview'] = (source == s) & (views >= 2)
    for name, lo, hi in [('2_7', 2, 8), ('8_31', 8, 32), ('32_127', 32, 128), ('128_plus', 128, 10**9)]:
        masks['pool_' + name] = (counts >= lo) & (counts < hi)
    assert set(masks) == set(metrics['panels'])
    diagnostics = {}
    for name, mask in masks.items():
        reported = metrics['panels'][name]; selected_rows = [r for r, keep in zip(rows, mask) if keep]
        assert reported['n'] == int(mask.sum())
        close(reported['retrieval_coverage'], (truth[mask] >= 0).mean())
        for arm in ARMS:
            mat = values[arm]['multi'][:, mask]; single = values[arm]['single'][:, mask]
            expected = reported['arms'][arm]
            close(mat.mean(), expected['mrr25']); close(mat.mean(1), expected['per_seed'])
            close((ranks[arm]['multi'][:, mask] == 1).mean(), expected['top1'])
            close((ranks[arm]['multi'][:, mask] <= 25).mean(), expected['recall25'])
            close(single.mean(), expected['single_view_mrr25'])
            close((mat - single).mean(), expected['multi_minus_single'])
        for comparison, expected in reported['comparisons'].items():
            left, right = comparison.split('_minus_')
            actual = interval(values[left]['multi'][:, mask] - values[right]['multi'][:, mask], selected_rows,
                              source_weighted=name == 'ood_primary_multiview')
            for field in ('delta_mrr25', 'ci95', 'per_seed_delta', 'n', 'dependency_groups'):
                close(actual[field], expected[field])
            for s, v in actual['per_source_delta'].items():
                close(v, expected['per_source_delta'][s])
        if name in ('enveda_new', 'ood_primary_multiview', 'multi_adduct', 'both_polarities', 'hard'):
            diagnostics[name] = {arm: interval(values[arm]['multi'][:, mask] - values[arm]['single'][:, mask],
                selected_rows, source_weighted=name == 'ood_primary_multiview') for arm in ARMS}
    # Secondary dissection, not a new confirmatory test: identify mixed-domain subgroup effects.
    pool_diagnostics = {}
    for name, mask in masks.items():
        if not name.startswith('pool_'):
            continue
        pool_diagnostics[name] = {}
        for domain, domain_mask in [('enveda', enveda), ('other_sources', ~enveda)]:
            selected = mask & domain_mask
            selected_rows = [r for r, keep in zip(rows, selected) if keep]
            pool_diagnostics[name][domain] = dict(n=int(selected.sum()),
                mrr25={a: float(values[a]['multi'][:, selected].mean()) for a in ARMS},
                consistent_minus_late=interval(values['consistent']['multi'][:, selected] - values['late']['multi'][:, selected], selected_rows))
    weighted_primary = {a: float(np.mean([values[a]['multi'][:, primary & (source == s)].mean()
        for s in manifest['primary_sources']])) for a in ARMS}
    formula_summary = {}
    for domain, mask in [('enveda', enveda), ('other_sources', ~enveda)]:
        formula_summary[domain] = {}
        for arm in ARMS:
            diagnostic = {k: np.array(v)[:, mask] for k, v in formula_diagnostics[arm].items()}
            formula_summary[domain][arm] = dict(n=int(mask.sum()),
                fraction_top1_errors_same_formula=float(diagnostic['wrong_same_formula'].sum() / diagnostic['top1_wrong'].sum()),
                hypothetical_oracle_formula_mrr25=float(rr(diagnostic['oracle_ranks']).mean()),
                measured_mrr25=float(values[arm]['multi'][:, mask].mean()))
    p = metrics['primary']
    close(weighted_primary['consistent'] - weighted_primary['late'], p['delta_mrr25'])
    expected_gate = dict(primary_ci_positive=p['ci95'][0] > 0, three_seeds_positive=all(v > 0 for v in p['per_seed_delta']),
        at_least_two_sources_positive=sum(v > 0 for v in p['per_source_delta'].values()) >= 2,
        enveda_nondegrading=metrics['panels']['enveda_new']['comparisons']['consistent_minus_late']['delta_mrr25'] >= 0)
    expected_gate['passed'] = all(expected_gate.values())
    assert expected_gate == metrics['gate']
    domain_description = {}
    for s in sorted({r['source'] for r in panel}):
        for split in sorted({r['split'] for r in panel if r['source'] == s}):
            selected = [r for r in panel if r['source'] == s and r['split'] == split]
            domain_description[split] = dict(n=len(selected), source=s,
                candidate_count_quantiles=np.quantile([r['candidate_count'] for r in selected], [0, .25, .5, .75, 1]).tolist(),
                views=dict(Counter(r['n_views'] for r in selected)),
                adducts=dict(Counter(v['adduct'] for r in selected for v in r['views'] if v['valid'])),
                instruments=dict(Counter(v['instrument'] for r in selected for v in r['views'] if v['valid'])))
    report = dict(status='PASS', checked_utc=datetime.now(timezone.utc).isoformat(), experiment=metrics['experiment'],
        verified_ranks=checked_ranks, verified_candidate_scores=checked_scores, verified_model_evaluations=9,
        verified_panel_metrics_and_intervals=len(masks), input_and_kernel_hashes_checked=True,
        split_audit=split_audit, validation_only_selection=True, all_training_finished_before_test=True,
        elapsed_seconds=metrics['elapsed_seconds'], training=training, amp_overflow_skipped_steps=sum(s['overflows'] for s in training),
        primary=p, source_weighted_primary_mrr25=weighted_primary, gate=metrics['gate'],
        multi_vs_single_secondary_intervals=diagnostics, pool_by_domain_exploratory=pool_diagnostics,
        formula_diagnostic_exploratory_not_a_deployable_score=formula_summary,
        domain_description=domain_description,
        limitations=['No multiple-comparison correction for secondary intervals',
            'Query bootstrap averages three fixed seeds; not full training-seed uncertainty',
            'Selected clean measured-precursor panel and 263971-structure catalog, not hidden Kaggle data',
            'Enveda vs other-source gap confounds chemistry, acquisition and dataset shifts'])
    (HERE / 'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('status', 'verified_ranks', 'verified_candidate_scores', 'verified_panel_metrics_and_intervals',
        'elapsed_seconds', 'amp_overflow_skipped_steps', 'source_weighted_primary_mrr25', 'primary', 'gate')}, indent=2))

if __name__ == '__main__':
    main()
