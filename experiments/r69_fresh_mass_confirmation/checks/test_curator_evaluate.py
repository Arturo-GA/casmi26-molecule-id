"""Small synthetic-only checks; never read real predictions or answer ledger."""
import copy
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('r69_evaluator_under_test', HERE/'curator_evaluate.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def fixture():
    rows = []
    for i in range(40):
        for arm in ev.ARMS:
            rows.append(dict(query_id=f'synthetic{i:02}', arm=arm,
                group='withdrawn' if i < 24 else 'intact_control', scaffold_group=str(i),
                rank25=2, top1=0, top3=1, top25=1, generated_target=0, accepted_target=0,
                returned_product_target=0, recovered_target=1,
                generated_target_has_prior_metadata=0, generated_target_stage_ranks={}, n_generated=0))
    return rows


def set_rank(rows, i, arm, rank):
    row = next(x for x in rows if x['query_id'] == f'synthetic{i:02}' and x['arm'] == arm)
    row.update(rank25=rank, top1=int(rank == 1), top3=int(0 < rank <= 3), top25=int(rank > 0))


results = []
equal = fixture()
a, p, s, ci, gate = ev.summarize(equal)
assert p['all_designed40']['delta_mrr25_exact'] == '0'
assert not gate['passed'] and gate['zero_individual_control_rr_damage']
assert ci['all_designed40']['ci95'] == [0.0, 0.0]
results.append('Identical40: zero gain, no positive gate, degenerate CI')

gain = fixture()
set_rank(gain, 0, ev.ARMS[1], 1)
a, p, s, ci, gate = ev.summarize(gain)
assert p['all_designed40']['delta_mrr25_exact'] == '1/80'
assert p['withdrawn']['delta_mrr25_exact'] == '1/48'
assert gate['passed'] and not gate['statistically_stable_positive']
assert ci['all_designed40']['includes_zero']
assert ev.summarize(gain)[3] == ci
results.append('One withdrawn gain: exact RR1/80, no stable claim, deterministic bootstrap')

unsafe = copy.deepcopy(gain)
set_rank(unsafe, 1, ev.ARMS[1], 1)
set_rank(unsafe, 24, ev.ARMS[1], 3)
a, p, s, ci, gate = ev.summarize(unsafe)
assert p['all_designed40']['delta_mrr25'] > 0
assert p['intact_control']['damaged_rr'] == 1 and not gate['passed']
results.append('Positive overall but one damaged control: gate rejects')

loss = fixture()
set_rank(loss, 0, ev.ARMS[1], 0)
a, p, s, ci, gate = ev.summarize(loss)
assert p['all_designed40']['delta_mrr25_exact'] == '-1/80' and not gate['passed']
results.append('Missing target in Top25: exact zero RR and negative delta')

for bad in (fixture()[:-1], fixture()[:78]+fixture()[:2]):
    try:
        ev.summarize(bad)
    except ValueError:
        pass
    else:
        raise AssertionError('Missing/duplicate query accepted')
results.append('Incomplete or duplicated pairs rejected')

technical = dict(status='PASS_PAIRED_R69_FINAL_TECHNICAL_REVIEW', manifest_sha256='fixture',
    labels_loaded=False, scientific_evaluation_done=False, query_truth_mapping_loaded=False,
    arms={arm: {'complete_sha256': arm} for arm in ev.ARMS})
ev.check_independent_gate(technical, {a:a for a in ev.ARMS}, 'fixture')
bad = copy.deepcopy(technical)
bad['arms'][ev.ARMS[1]]['complete_sha256'] = 'wrong'
try:
    ev.check_independent_gate(bad, {a:a for a in ev.ARMS}, 'fixture')
except ValueError:
    pass
else:
    raise AssertionError('Wrong independent freeze accepted')
results.append('Independent technical gate bound to both exact freezes')

legacy = ev.load_module('r69_test_pinned_legacy_audit', ev.LEGACY_PATH, ev.LEGACY_SHA)
_, adaptation = ev.prediction_auditor(legacy)
results.append('Pinned scientific lineage audit adapted only N20 to40')
report = dict(status='PASS_SYNTHETIC_R69_EVALUATOR_CHECKS', utc=ev.utc(),
    evaluator_sha256=ev.sha(HERE/'curator_evaluate.py'), tests=results,
    prediction_audit_adaptation=adaptation, real_predictions_read=False,
    labels_read=False, other_reserves_read=False, GPU=False, network=False)
ev.save(HERE/'checks/CURATOR_EVALUATOR_TESTS.json', report)
print(json.dumps(report, indent=2))
