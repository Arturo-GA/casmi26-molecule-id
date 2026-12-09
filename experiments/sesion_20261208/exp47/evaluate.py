"""Evaluate SHA-256-frozen IOKR predictions and matched controls."""

import csv

from blind import BASELINES, OUT, PANELS, STATUSES, digest, dump, load, registered_inputs, unique
from core import ROOT, mean_rank, np, rank_stats


def official_rank(keys, truth):
    try:
        return keys[:25].index(truth) + 1
    except ValueError:
        return 0


def diagnostic_rank(window, scores, truth):
    if truth not in scores or truth not in window:
        return 0
    keys = [key for key in unique(window) if key in scores]
    return mean_rank(np.array([scores[key] for key in keys]), keys.index(truth))


def paired(before, after):
    before_ranks = [row['base_rank'] for row in before]
    after_ranks = [row['rank'] for row in after]
    before_stats = rank_stats(before_ranks)
    after_stats = rank_stats(after_ranks)
    return {**after_stats, 'delta_mrr': after_stats['mrr_at25'] - before_stats['mrr_at25'],
            'rank1_gains': sum(a == 1 and b != 1 for a, b in zip(after_ranks, before_ranks)),
            'rank1_losses': sum(b == 1 and a != 1 for a, b in zip(after_ranks, before_ranks)),
            'rescued_top25': sum(0 < a <= 25 and (b == 0 or b > 25) for a, b in zip(after_ranks, before_ranks)),
            'lost_top25': sum(0 < b <= 25 and (a == 0 or a > 25) for a, b in zip(after_ranks, before_ranks)),
            'changes': sum(row['changed'] for row in after), 'rescued_ids': [row['molecule_id'] for row, old in zip(after, before_ranks) if old == 0 and 0 < row['rank'] <= 25]}


def run():
    specified = load(OUT / 'inputs_freeze.json')
    receipt = load(OUT / 'prediction_freeze.json')
    assert registered_inputs() == specified and digest(OUT / 'inputs_freeze.json') == receipt['input_sha256']
    assert digest(OUT / 'train_keys.json') == receipt['train_keys_sha256']
    assert digest(OUT / 'validation.json') == receipt['validation_sha256']
    for panel, item in receipt['panels'].items():
        assert digest(OUT / f'{panel}_blind.json') == item['output_sha256']
    trained = set(load(OUT / 'train_keys.json'))
    summary = {'panels': {}, 'prediction_freeze_sha256': digest(OUT / 'prediction_freeze.json')}
    for panel, folder in PANELS.items():
        truth_path = ROOT / folder / 'labels.json'
        truth = {row['molecule_id']: row['truth_metric_key'] for row in load(truth_path)}
        assert not trained.intersection(truth.values()), f'Label leakage in {panel}'
        predictions = load(OUT / f'{panel}_blind.json')
        assert predictions.keys() == truth.keys()
        baseline, diagnostic, controls = [], [], []
        for mid, item in predictions.items():
            key = truth[mid]
            base = item['base']
            extra_38 = item['exp38']
            extra_36 = item['exp36']
            widened = base + extra_38 + extra_36
            baseline.append({'molecule_id': mid, 'base_rank': official_rank(base, key),
                             'truth_exp38': key in extra_38, 'truth_exp36': key in extra_36,
                             'truth_expanded': key in widened})
            for arm, row in item['arms'].items():
                scores = row['scores']
                promote = row['top10_promotion']
                tail = row['tail_insertion']
                promoted = [promote] + [candidate for candidate in base if candidate != promote] if promote else base
                inserted = base[:24] + [tail] if tail and panel in BASELINES else base
                common = {'molecule_id': mid, 'arm': arm}
                diagnostic.append({**common, 'rank_reordered': diagnostic_rank(base, scores, key),
                                   'rank_expanded': diagnostic_rank(widened, scores, key),
                                   'rank_exp38_only': diagnostic_rank(extra_38, scores, key),
                                   'scored': bool(scores), 'modes': len(item['modes']),
                                   'max_spectral_similarity': row['max_spectral_similarity']})
                controls.append({**common, 'promotion_rank': official_rank(promoted, key), 'promotion_changed': base != promoted,
                                 'insertion_rank': official_rank(inserted, key), 'insertion_changed': base != inserted,
                                 'promote': promote, 'tail': tail})
        output = {'labels_sha256': digest(truth_path), 'truth_overlap_train': 0,
                  'input_coverage': receipt['panels'][panel], 'base': rank_stats([r['base_rank'] for r in baseline]),
                  'exact_in_expanded': sum(r['truth_expanded'] for r in baseline),
                  'exact_in_exp38': sum(r['truth_exp38'] for r in baseline),
                  'exact_in_exp36': sum(r['truth_exp36'] for r in baseline),
                  'additional_truth_not_in_base': sum(r['truth_expanded'] and not r['base_rank'] for r in baseline), 'arms': {}}
        if panel in BASELINES:
            comparison = load(ROOT / 'exp19/results' / panel / 'summary.json')['analysis']['full']['fresh']
            assert abs(comparison['original_mrr'] - output['base']['mrr_at25']) < 1e-10, (panel, comparison, output['base'])
            output['exp19_reference'] = comparison
        for arm in STATUSES:
            rows = [row for row in diagnostic if row['arm'] == arm]
            actions = [row for row in controls if row['arm'] == arm]
            output['arms'][arm] = {
                'rank_reordered': rank_stats([row['rank_reordered'] for row in rows]),
                'rank_expanded': rank_stats([row['rank_expanded'] for row in rows]),
                'rank_exp38_only': rank_stats([row['rank_exp38_only'] for row in rows]),
                'coverage': sum(row['scored'] for row in rows),
                'median_nearest_similarity': float(np.median([row['max_spectral_similarity'] for row in rows if row['scored']])) if any(row['scored'] for row in rows) else None,
                'exp38_only_exact_ranks': sorted(row['rank_exp38_only'] for row in rows if row['rank_exp38_only'] > 0),
            }
            if panel in BASELINES:
                for policy in ('promotion', 'insertion'):
                    after = [{'molecule_id': row['molecule_id'], 'changed': row[f'{policy}_changed'],
                              'rank': row[f'{policy}_rank']} for row in actions]
                    output['arms'][arm][policy] = paired(baseline, after)
        out_file = OUT / f'{panel}_paired.csv'
        with out_file.open('w', encoding='utf-8', newline='') as handle:
            cols_baseline = [key for key in baseline[0] if key != 'molecule_id']
            cols_actions = [key for key in controls[0] if key not in {'molecule_id', 'arm'}]
            writer = csv.DictWriter(handle, fieldnames=[*diagnostic[0], *cols_baseline, *cols_actions])
            writer.writeheader()
            base_by_id = {row['molecule_id']: row for row in baseline}
            for scores, actions in zip(diagnostic, controls):
                writer.writerow({**base_by_id[scores['molecule_id']], **scores, **actions})
        summary['panels'][panel] = output
        print(panel, {k: (v['rank_expanded']['mrr_at25'], (v.get('promotion') or {}).get('delta_mrr')) for k, v in output['arms'].items()}, flush=True)
    dump(OUT / 'results.json', summary)


if __name__ == '__main__':
    run()
