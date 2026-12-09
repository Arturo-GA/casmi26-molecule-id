"""Open external labels only after the regioisomer outputs and score controls are sealed."""

from collections import Counter
import csv

from generate import OUT, PANELS, ROOT, digest, dump, load
from score import EPS, verify_generation


def first_position(rows, truth):
    return rows[:25].index(truth) + 1 if truth in rows[:25] else 0


def reciprocal(rank):
    return 1. / rank if rank else 0.


def rank_in_fz(rows, key, channel):
    hits = rows.get(key)
    if hits is None or hits[channel] is None:
        return None
    values = [value[channel] for value in rows.values() if value[channel] is not None]
    return [1 + sum(v > hits[channel] + EPS for v in values), sum(v >= hits[channel] - EPS for v in values)]


def run():
    generation = verify_generation()
    frozen = load(OUT / 'prediction_freeze.json')
    assert digest(OUT / 'generation_freeze.json') == frozen['generated']
    assert all(digest(ROOT / name) == expected for name, expected in frozen['pubchem'].items())
    for panel, expected in frozen['scored'].items():
        assert digest(OUT / f'{panel}_scored.json') == expected
    assert all(digest(ROOT / entry['file']) == entry['sha256'] for entry in frozen['source_logits'].values())
    report = {}
    for panel in PANELS:
        labels_path = ROOT / PANELS[panel] / 'labels.json'
        gold = {row['molecule_id']: row for row in load(labels_path)}
        queries = load(OUT / f'{panel}_scored.json')
        assert gold.keys() == queries.keys()
        records, joint, guards = [], Counter(), {}
        for mid, row in queries.items():
            truth = gold[mid]['truth_metric_key']
            products = row['products']
            truth_item = products.get(truth)
            original = first_position(row['base'], truth)
            missing = {key: value for key, value in products.items() if not value['in_top25']}
            summary = {'molecule_id': mid, 'name': gold[mid].get('name'), 'truth_key': truth,
                       'n_parents': len(row['parents']), 'tie_at_parent_cut': row['parent_cut_tie'],
                       'n_products': len(products), 'n_missing': len(missing), 'baseline_rank': original,
                       'generated_truth': bool(truth_item), 'truth_parents': len(truth_item['parents']) if truth_item else 0,
                       'truth_in_exp19': truth_item['in_exp19'] if truth_item else None,
                       'truth_in_frozen_pubchem': truth_item['in_pubchem_snapshot'] if truth_item else None,
                       'truth_fz_range': rank_in_fz(products, truth, 'real'), 'truth_donor_range': rank_in_fz(products, truth, 'donor')}
            joint.update(row['chemistry'])
            for (key, item) in products.items():
                joint['product_rows'] += 1
                joint['outside_baseline_rows'] += int(key in missing)
                joint['outside_exp19_rows'] += int(not item['in_exp19'])
                joint['outside_pubchem_snapshot_rows'] += int(not item['in_pubchem_snapshot'])
                joint['supported_by_multiple_parents_rows'] += int(len(item['parents']) >= 2)
            for arm, status in row['actions'].items():
                key = status['key']
                assert key is None or key in missing
                final = row['base'][:24] + [key] if key else row['base']
                after = first_position(final, truth)
                summary[f'{arm}_rank'] = after
                summary[f'{arm}_winner'] = key
                summary[f'{arm}_best_ties'] = status['tied_best']
                count = guards.setdefault(arm, Counter())
                count['proposed'] += int(bool(key))
                count['rescues'] += int(not original and bool(after))
                count['losses'] += int(bool(original) and not after)
                count['delta_rr_sum'] += reciprocal(after) - reciprocal(original)
                count['tied_queries'] += int(status['tied_best'] >= 2)
                count['queries_eligible'] += int(bool(status['eligible']))
            records.append(summary)
        with (OUT / f'{panel}_paired.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        found = [r for r in records if r['generated_truth']]
        new = [r for r in found if not r['baseline_rank']]
        arms = {arm: {**dict(count), 'delta_mrr_at25': count['delta_rr_sum'] / len(gold),
                      'rescued_ids': [r['molecule_id'] for r in records if not r['baseline_rank'] and r[f'{arm}_rank']]}
                for arm, count in guards.items()}
        report[panel] = {'queries': len(gold), 'with_parents': sum(r['n_parents'] > 0 for r in records),
                         'with_products': sum(r['n_products'] > 0 for r in records),
                         'parent_cut_ties': sum(r['tie_at_parent_cut'] for r in records), 'chemistry': dict(joint),
                         'labels_sha256': digest(labels_path), 'exact_products': len(found), 'exact_basal_omissions': new,
                         'exact_omissions_outside_exp19': sum(not r['truth_in_exp19'] for r in new),
                         'exact_omissions_outside_pubchem': sum(not r['truth_in_frozen_pubchem'] for r in new), 'arms': arms}
        print(panel, 'matched', len(found), 'omitted', len(new), 'rescues', arms['real']['rescues'], flush=True)
    dump(OUT / 'results.json', {'panels': report, 'prediction_freeze': digest(OUT / 'prediction_freeze.json'),
         'generation_seconds': generation['seconds'], 'score_seconds': frozen['seconds']})


if __name__ == '__main__':
    run()
