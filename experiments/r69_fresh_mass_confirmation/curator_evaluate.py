"""Single preinscribed R69 evaluation. No label access before two freezes + root notice.

This module is inert on import. Preparation/tests use synthetic cases only.
Actual execution requires the pinned independent paired technical gate and an
explicit command-line acknowledgement issued AFTER the root's authorization.
"""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from rdkit import rdBase
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARMS = ('baseline_observer', 'mass_delta_only')
BOOTSTRAPS = 5000
BOOTSTRAP_SEED = 690611
PINS = {
    'panel/PANEL_FREEZE.json': '589b1f3af7c16cf6b1b2fc3de1b7ea63c70e49573c8254af3f8c3fe63418fd30',
    'panel/safe_manifest.json': '90af75dde237d51e6efc4f8a0cfe79d13dc1a86e20e658b8de1b4aeb5d2fde08',
    'consumers/BUILD.json': 'ea3ec4090f1f684e1b2f8a33ce1b42c5f3a946bd5e7fbae43b94f7da823fff02',
    'consumers/upload/launch_manifest.json': '71b164e1a7ba3f05b186cba3b9573e4f31e98f1c84eabffa976fbbd71f1031dc',
    'bounded_handoff_v2.py': '43cecefd6aa228a50b1c836e8d66a8eef2ab8157b949d3be19c3a201d7f6f8e7',
}
LEGACY_PATH = ROOT/'experiments/r68_full_mass_repair/curator_evaluate.py'
LEGACY_SHA = 'cf499f963abcab724cc2b3eb8cff36df73778f331ca36ef791aeef932a6a9c3c'
SOURCE = 'dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
CACHE = '7107c48e51328b43ea6225f0a0aaea05f6bc92011d5121b734a292be317e95e9'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def utc():
    return datetime.now(timezone.utc).isoformat()


def load_module(name, path, digest):
    check(sha(path) == digest, 'Pinned source changed: '+str(path.name))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def prediction_auditor(legacy):
    """Reuse the exact R68 scientific audit, changing only its fixed N20 guard.

    This compiles an isolated function in a copy of the pinned module namespace;
    the R68 file/module and metrics are not modified. Source replacement is exact,
    counted once, and committed in EVALUATOR_FREEZE.json.
    """
    source = inspect.getsource(legacy.audit_predictions)
    before = "check(len(rows)==len(traces)==20,'Wrong actual prediction/trace count')"
    after = "check(len(rows)==len(traces)==len(qids),'Wrong actual prediction/trace count')"
    check(source.count(before) == 1, 'Unexpected R68 audit source')
    adapted = source.replace(before, after)
    namespace = dict(vars(legacy))
    exec(compile(adapted, '<R69 audit_predictions N=qids>', 'exec'), namespace)
    return namespace['audit_predictions'], {
        'original_sha256': hashlib.sha256(source.encode()).hexdigest(),
        'adapted_sha256': hashlib.sha256(adapted.encode()).hexdigest(),
        'sole_change': 'prediction/trace count20 -> len(qids), asserted40 by R69 panel gate',
    }


def rr(rank):
    return Fraction(1, rank) if rank else Fraction(0)


def bootstrap_scaffold(private):
    """Paired cluster percentile CI, resampling whole scaffolds with replacement.

    The fixed panel has one identity per scaffold. General cluster sum/count
    calculation is retained so this is explicitly a scaffold, not row, bootstrap.
    No p-value, selection, gate optimization, or exclusion is performed.
    """
    out = {}
    for group in ('withdrawn', 'intact_control', 'all_designed40'):
        rows = [x for x in private if group == 'all_designed40' or x['group'] == group]
        baseline = {x['query_id']: x for x in rows if x['arm'] == ARMS[0]}
        mass = {x['query_id']: x for x in rows if x['arm'] == ARMS[1]}
        clusters = {}
        for q in sorted(baseline):
            item = baseline[q]
            delta = float(rr(mass[q]['rank25'])-rr(item['rank25']))
            clusters.setdefault(str(item['scaffold_group']), []).append(delta)
        check(bool(clusters), 'No scaffolds for bootstrap')
        ordered = [clusters[k] for k in sorted(clusters)]
        sums = np.asarray([sum(v) for v in ordered], dtype=np.float64)
        counts = np.asarray([len(v) for v in ordered], dtype=np.int64)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draws = rng.integers(0, len(ordered), size=(BOOTSTRAPS, len(ordered)))
        means = sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
        lo, hi = np.quantile(means, [0.025, 0.975], method='linear')
        out[group] = {
            'scaffold_groups': len(ordered), 'replicates': BOOTSTRAPS,
            'seed': BOOTSTRAP_SEED, 'method': 'paired_scaffold_cluster_percentile_linear_quantile',
            'ci95': [float(lo), float(hi)], 'includes_zero': bool(lo <= 0 <= hi),
            'strictly_positive_interval': bool(lo > 0),
        }
    return out


def summarize(private):
    check(len(private) == 80, 'Expected exactly40 paired queries')
    by_arm = {a: {x['query_id']: x for x in private if x['arm'] == a} for a in ARMS}
    check(all(len(v) == 40 for v in by_arm.values()), 'Duplicate/missing paired identities')
    check(set(by_arm[ARMS[0]]) == set(by_arm[ARMS[1]]), 'Unpaired queries')
    for q, b in by_arm[ARMS[0]].items():
        m = by_arm[ARMS[1]][q]
        check(b['group'] == m['group'] and b['scaffold_group'] == m['scaffold_group'], 'Pair grouping changed')
        check(b['group'] in ('withdrawn', 'intact_control'), 'Unknown stratum')
        check(all(isinstance(v['rank25'], int) and 0 <= v['rank25'] <= 25 for v in (b, m)), 'Invalid rank')
    check(sum(x['group'] == 'withdrawn' for x in by_arm[ARMS[0]].values()) == 24, 'Withdrawn denominator changed')
    check(len({x['scaffold_group'] for x in by_arm[ARMS[0]].values()}) == 40, 'Panel scaffold count changed')
    aggregate, paired, survival = {}, {}, {}
    fields = ('top1', 'top3', 'top25', 'generated_target', 'accepted_target',
              'returned_product_target', 'recovered_target', 'generated_target_has_prior_metadata')
    for group in ('withdrawn', 'intact_control', 'all_designed40'):
        rows = [x for x in private if group == 'all_designed40' or x['group'] == group]
        b = {x['query_id']: x for x in rows if x['arm'] == ARMS[0]}
        m = {x['query_id']: x for x in rows if x['arm'] == ARMS[1]}
        aggregate[group] = {}
        for arm in ARMS:
            ar = [x for x in rows if x['arm'] == arm]
            mean = sum((rr(x['rank25']) for x in ar), Fraction(0))/len(ar)
            aggregate[group][arm] = {
                'n': len(ar), 'counts': {f: sum(x[f] for x in ar) for f in fields},
                'mrr25': float(mean), 'mrr25_exact': str(mean),
                'generated_proposals': sum(x['n_generated'] for x in ar),
            }
        deltas = [rr(m[q]['rank25'])-rr(b[q]['rank25']) for q in b]
        mean = sum(deltas, Fraction(0))/len(b)
        paired[group] = {
            'delta_mrr25': float(mean), 'delta_mrr25_exact': str(mean),
            'improved_rr': sum(d > 0 for d in deltas),
            'damaged_rr': sum(d < 0 for d in deltas), 'unchanged_rr': sum(d == 0 for d in deltas),
            'paired_counts': {f: {
                'new_successes': sum(m[q][f] > b[q][f] for q in b),
                'lost_successes': sum(m[q][f] < b[q][f] for q in b),
            } for f in ('top1', 'top3', 'top25', 'generated_target')},
        }
        newly_generated = [q for q in b if m[q]['generated_target'] and not b[q]['generated_target']]
        lost_generated = [q for q in b if b[q]['generated_target'] and not m[q]['generated_target']]
        survival[group] = {
            'new_generated_targets': len(newly_generated),
            'new_generated_targets_final_top25': sum(m[q]['top25'] for q in newly_generated),
            'new_generated_targets_final_top3': sum(m[q]['top3'] for q in newly_generated),
            'new_generated_targets_final_top1': sum(m[q]['top1'] for q in newly_generated),
            'new_generated_targets_prior_metadata': sum(m[q]['generated_target_has_prior_metadata'] for q in newly_generated),
            'lost_generated_targets': len(lost_generated),
            'lost_generated_targets_previously_top25': sum(b[q]['top25'] for q in lost_generated),
            'stage_survival_counts': {},
        }
        stages = sorted({stage for x in rows for stage in x['generated_target_stage_ranks']})
        for stage in stages:
            survival[group]['stage_survival_counts'][stage] = {
                arm: sum(x['generated_target_stage_ranks'].get(stage, 0) > 0 for x in rows if x['arm'] == arm)
                for arm in ARMS
            }
    uncertainty = bootstrap_scaffold(private)
    positive = Fraction(paired['all_designed40']['delta_mrr25_exact']) > 0
    safe = paired['intact_control']['damaged_rr'] == 0
    gate = {
        'passed': bool(positive and safe), 'overall_mean_rr_strictly_positive': positive,
        'zero_individual_control_rr_damage': safe,
        'statistically_stable_positive': bool(positive and safe and uncertainty['all_designed40']['strictly_positive_interval']),
        'confidence_interval_is_uncertainty_not_new_selection_gate': True,
        'submission_authorized_by_this_result': False,
    }
    return aggregate, paired, survival, uncertainty, gate


def score_once(indexed, answers, key_fn):
    check(len(answers['cases']) == 40, 'Wrong answer denominator')
    qids = set(indexed[ARMS[0]])
    check({x['case_id'] for x in answers['cases']} == qids == set(indexed[ARMS[1]]), 'Answer alignment differs')
    check(sum(x['structure_withdrawn'] for x in answers['cases']) == 24, 'Answer allocation changed')
    private = []
    for x in answers['cases']:
        q, truth = x['case_id'], x['key']
        check(key_fn(x['smiles']) == truth, 'Answer metric commitment changed')
        group = 'withdrawn' if x['structure_withdrawn'] else 'intact_control'
        for arm in ARMS:
            v = indexed[arm][q]
            rank = v['rank25'].index(truth)+1 if truth in v['rank25'] else 0
            if group == 'withdrawn':
                check(truth not in v['recovered'], 'Withdrawn truth was retrieved')
            private.append({
                'query_id': q, 'arm': arm, 'group': group, 'scaffold_group': str(x['scaffold_group']),
                'rank25': rank, 'mrr25': float(rr(rank)),
                'top1': int(rank == 1), 'top3': int(0 < rank <= 3), 'top25': int(rank > 0),
                'generated_target': int(truth in v['generated']), 'accepted_target': int(truth in v['accepted']),
                'returned_product_target': int(truth in v['produced']), 'recovered_target': int(truth in v['recovered']),
                'generated_target_has_prior_metadata': int(v['metadata'].get(truth, False)),
                'generated_target_stage_ranks': v['stage_ranks'].get(truth, {}), 'n_generated': v['n_generated'],
            })
    return private


def check_independent_gate(gate, freezes, manifest_sha):
    check(gate.get('status') == 'PASS_PAIRED_R69_FINAL_TECHNICAL_REVIEW', 'Independent paired technical gate not PASS')
    check(gate.get('manifest_sha256') == manifest_sha, 'Independent gate manifest differs')
    check(all(gate.get(f) is False for f in ('labels_loaded', 'scientific_evaluation_done', 'query_truth_mapping_loaded')), 'Independent technical gate was unblinded')
    check(set(gate.get('arms', {})) == set(ARMS), 'Independent gate arm coverage differs')
    for arm in ARMS:
        check(gate['arms'][arm].get('complete_sha256') == freezes[arm], 'Independent gate freeze differs')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline-dir', type=Path, required=True)
    ap.add_argument('--mass-dir', type=Path, required=True)
    ap.add_argument('--baseline-freeze', required=True)
    ap.add_argument('--mass-freeze', required=True)
    ap.add_argument('--technical-gate', type=Path, required=True)
    ap.add_argument('--technical-gate-sha256', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--ack-after-root-freeze-and-technical-pass', action='store_true')
    args = ap.parse_args()
    check(args.ack_after_root_freeze_and_technical_pass, 'Explicit root two-freeze + independent PASS notice is required')
    check(not args.out.exists(), 'Refuse overwriting an evaluation')
    check(rdBase.rdkitVersion == '2026.03.3', 'Wrong RDKit metric version')
    check(args.baseline_dir.resolve() != args.mass_dir.resolve(), 'Arms must be isolated')
    evaluator_freeze = read(HERE/'EVALUATOR_FREEZE.json')
    check(evaluator_freeze.get('status') == 'FROZEN_BEFORE_R69_LABEL_JOIN', 'Evaluator not frozen')
    check(evaluator_freeze['evaluator_sha256'] == sha(__file__), 'Evaluator changed after freeze')
    check(evaluator_freeze['protocol_sha256'] == sha(HERE/'PROTOCOL.txt'), 'Preinscribed protocol changed')
    check(evaluator_freeze['metric_source_sha256'] == sha(ROOT/'tools/metric_key.py'), 'Metric implementation changed')
    for relative, digest in PINS.items():
        check(sha(HERE/relative) == digest, 'Pinned artifact changed: '+relative)
    manifest = read(HERE/'panel/safe_manifest.json')
    for relative, digest in read(HERE/'panel/PANEL_FREEZE.json')['files'].items():
        check(sha(HERE/'panel'/relative) == digest, 'Panel/mask artifact changed: '+relative)
    freezes = dict(zip(ARMS, (args.baseline_freeze, args.mass_freeze)))
    check(sha(args.technical_gate) == args.technical_gate_sha256, 'Independent technical receipt changed')
    technical = read(args.technical_gate)
    check_independent_gate(technical, freezes, PINS['consumers/upload/launch_manifest.json'])
    legacy = load_module('r69_frozen_r68_audit', LEGACY_PATH, LEGACY_SHA)
    audit_predictions, adaptation = prediction_auditor(legacy)
    check(evaluator_freeze['prediction_audit_adaptation'] == adaptation, 'Scientific audit adaptation changed')
    handoff = load_module('r69_frozen_handoff_gate', HERE/'bounded_handoff_v2.py', PINS['bounded_handoff_v2.py'])
    build = read(HERE/'consumers/BUILD.json')
    sample = pd.read_csv(HERE/'panel/sample.csv', dtype=str, keep_default_na=False)
    qids = set(sample.molecule_id)
    check(len(sample) == len(qids) == 40, 'Panel denominator differs')
    mp = manifest['mask_payload']
    guard = legacy.IdentityCheck(read(HERE/'panel'/mp['reference_mask_relative_path']), HERE/'panel'/mp['lookup_relative_path'])
    indexed, counts, runtime, receipts = {}, {}, {}, {}
    for arm, folder in zip(ARMS, (args.baseline_dir, args.mass_dir)):
        folder = folder.resolve()
        check(sha(folder/'r68_complete.json') == freezes[arm], 'Root frozen complete changed')
        check(sha(folder/'OUTPUT_FREEZE.json') == technical['arms'][arm]['output_freeze_sha256'], 'Independent freeze receipt changed')
        receipts[arm] = handoff.validate_consumer(folder, arm, build)
        done = read(folder/'r68_complete.json')
        check(done['source_sha256'] == SOURCE and done['engine2_cache_sha256'] == CACHE, 'Scientific source/cache differs')
        indexed[arm], counts[arm] = audit_predictions(folder, done, arm, qids, guard)
        runtime[arm] = read(folder/'r68_runtime_audit.json')
    for field in ('source_sha256', 'query_sha256', 'sample_sha256', 'mask_sha256', 'lookup_sha256',
                  'prior_sha256', 'engine1_weights', 'payload_manifest_sha256', 'runtime_source_sha256'):
        check(runtime[ARMS[0]][field] == runtime[ARMS[1]][field], 'Paired intervention changed '+field)
    for q in qids:
        b, m = (indexed[a][q] for a in ARMS)
        check(abs(b['mass']-m['mass']) <= 1e-8 and b['recovered'] == m['recovered'], 'Inputs/recovery differ between arms')
    args.out.mkdir(parents=True)
    save(args.out/'LABEL_JOIN_GATE.json', {
        'utc': utc(), 'status': 'PASS_BEFORE_R69_LABEL_JOIN', 'complete_sha256': freezes,
        'evaluator_sha256': sha(__file__), 'evaluator_freeze_sha256': sha(HERE/'EVALUATOR_FREEZE.json'),
        'protocol_sha256': sha(HERE/'PROTOCOL.txt'), 'panel_manifest_sha256': sha(HERE/'panel/safe_manifest.json'),
        'independent_technical_gate_sha256': args.technical_gate_sha256,
        'technical_receipts': receipts, 'lineage_and_candidate_audit': counts,
        'answers_opened': False, 'other_reserves_read': False,
        'full_library_exclusion_runtime_attested_exported_candidates_independently_checked': True,
    })
    # The sole label read is deliberately below every technical/freeze gate.
    answer_path = HERE/'panel/curator_private/answers_DO_NOT_OPEN_BEFORE_FREEZE.json'
    check(sha(answer_path) == manifest['private_answers_commitment_sha256'], 'Private answer commitment changed')
    private = score_once(indexed, read(answer_path), legacy.key)
    aggregate, paired, survival, uncertainty, gate = summarize(private)
    private_dir = args.out/'curator_private'
    private_dir.mkdir()
    save(private_dir/'per_query_private.json', private)
    result = {
        'utc': utc(), 'status': 'COMPLETE_PREINSCRIBED_R69_FRESH40_EVALUATION',
        'complete_sha256': freezes, 'label_join_gate_sha256': sha(args.out/'LABEL_JOIN_GATE.json'),
        'group_aggregates': aggregate, 'paired_vs_original': paired,
        'generation_survival': survival, 'scaffold_bootstrap': uncertainty, 'preinscribed_gate': gate,
        'limits': [
            'New identities/scaffolds relative to R67/R68; global historical freshness unverified.',
            'All40 public NP identities are exposed to public training/MSG and prior pipeline development.',
            'Retrieval withdrawal is a mechanism test, not unknown-to-all-weights class3 generalization.',
            'Unchanged documentary metadata may describe generated targets.',
            'Engine2 is reused from one sealed R69 producer; no new Engine2 computation in consumers.',
            'Upstream public ranker generation provenance remains unresolved; research only.',
            'MRR describes the designed24/16 mixture, not expected Kaggle leaderboard performance.',
            'One fixed comparison; bootstrap uncertainty does not justify tuning on these answers.',
        ],
        'research_only': True, 'submission': False, 'submission_eligibility_established': False,
        'new_training': False, 'other_reserves_read': False,
    }
    save(args.out/'RESULTS.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
