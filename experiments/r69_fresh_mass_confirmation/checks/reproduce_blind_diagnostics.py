"""Reproduce label-free R69 prediction and parent counts from frozen outputs.

Reads only the two prediction exports and control generation trace. Does not
open answers, infer cohort assignments, or execute models. Prints aggregates.
"""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'consumers/output_v1'


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def main():
    names = ('baseline_observer', 'mass_delta_only')
    rows = {
        arm: {r['query_id']: r for r in read_rows(OUTPUT / arm / 'r68_predictions.jsonl')}
        for arm in names
    }
    baseline, mass = (rows[a] for a in names)
    assert len(baseline) == 40 and baseline.keys() == mass.keys()
    changes = []
    lower = upper = 0.0
    for q, b in baseline.items():
        m = mass[q]
        kb = [r['key'] for r in b['final_top25']]
        km = [r['key'] for r in m['final_top25']]
        assert len(kb) == len(set(kb)) == len(km) == len(set(km)) == 25
        gb = {r.get('metric_key', r['key']) for r in b['generated_proposals']}
        gm = {r.get('metric_key', r['key']) for r in m['generated_proposals']}
        changes.append((kb != km, set(kb) != set(km), kb[0] != km[0], len(gm-gb), len(gb-gm)))
        rb = {k: 1/(i+1) for i, k in enumerate(kb)}
        rm = {k: 1/(i+1) for i, k in enumerate(km)}
        possible = [0.0] + [rm.get(k, 0)-rb.get(k, 0) for k in rb.keys() | rm.keys()]
        lower += min(possible)/40
        upper += max(possible)/40
    traces = read_rows(OUTPUT / names[0] / 'r68_engine1_trace.jsonl')
    assert len(traces) == 40
    parents = [p for r in traces for p in r['generation_audit']['parents']]
    assert all('matching_combos' in p and p['max_steps'] == 2 for p in parents)
    assert all(r['generation_audit']['audit_complete'] for r in traces)
    result = {
        'labels_loaded': False,
        'queries': 40,
        'changed_final_orders': sum(x[0] for x in changes),
        'changed_final_sets': sum(x[1] for x in changes),
        'changed_top1': sum(x[2] for x in changes),
        'total_generated_additions': sum(x[3] for x in changes),
        'total_generated_removals': sum(x[4] for x in changes),
        'label_free_mrr_delta_bounds': [lower, upper],
        'selected_parents': len(parents),
        'parents_with_no_mass_combinations': sum(p['matching_combos'] == 0 for p in parents),
        'parents_with_mass_combinations': sum(p['matching_combos'] > 0 for p in parents),
        'parents_with_mass_combinations_but_no_return': sum(
            p['matching_combos'] > 0 and p['raw_returned'] == 0 for p in parents),
        'parents_raw_cap_reached': sum(bool(p['parent_output_cap_reached']) for p in parents),
        'parents_reaction_budget_exhausted': sum(bool(p['reaction_budget_exhausted']) for p in parents),
        'queries_accepted_cap_reached': sum(bool(r['generation_audit']['accepted_total_cap_reached']) for r in traces),
        'source_hashes': {
            arm: hashlib.sha256((OUTPUT / arm / 'r68_predictions.jsonl').read_bytes()).hexdigest()
            for arm in names
        },
        'limitation': 'No correctness or unseen-molecule performance inferred; later neighbors are not exported.',
    }
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
