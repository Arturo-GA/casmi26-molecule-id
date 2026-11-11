"""Adversarial, offline handoff gates. Synthetic receipts, never labels/scores."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
from datetime import datetime, timezone
from copy import deepcopy
import hashlib, importlib.util, json, shutil, sys, uuid
import numpy as np
import pandas as pd
from unittest.mock import patch

CHECKS = Path(__file__).resolve().parent
EXP = CHECKS.parent
REPO = EXP.parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


controller_path = EXP / 'bounded_handoff.py'
controller_sha = sha(controller_path)
controller = load('r69_bounded_review_target', controller_path)
payload = EXP / 'upload'
consumers = EXP / 'consumers'
build = read(consumers / 'BUILD.json')
manifest = read(consumers / 'upload/launch_manifest.json')
fixture_path = CHECKS / ('bounded_fixture_' + uuid.uuid4().hex)
fixture_path.mkdir()
records = []


def check(name, function, rejection_expected):
    try:
        function()
        rejected = False; reason = None
    except (AssertionError, KeyError, ValueError, TypeError, FileNotFoundError) as error:
        rejected = True; reason = type(error).__name__ + ': ' + str(error)[:200]
    records.append(dict(name=name, expected='REJECT' if rejection_expected else 'ACCEPT',
                        observed='REJECT' if rejected else 'ACCEPT', passed=rejected == rejection_expected, reason=reason))


# This input is the external reviewer's explicitly synthetic catalogue fixture.
cpu = read(EXP / 'pubchem_preflight/checks/synthetic_b90aaf72bd/second/r69_pubchem_preflight.json')
query = pd.read_parquet(payload / 'queries.parquet', columns=['molecule_id', 'precursor_mz', 'adduct'])
chem_path = REPO / 'research/r67_class3_generation_audit/public_source/casmi26-v3-models/code/casmi/chem.py'
assert sha(chem_path) == '99474f23d8a67040b0c0f8c70e73592a6f7f656f50103e350ca473451e2169f1'
chem = load('r69_public_chem_for_gate_fixture', chem_path)
query['neutral_mass'] = chem.neutral_mass(query.precursor_mz.values.astype(np.float64), query.adduct.values)
groups = list(query.groupby('molecule_id', sort=False))
assert len(groups) == 40
cpu['bindings']['payload_manifest_sha256'] = sha(payload / 'launch_manifest.json')
for name in cpu['bindings']['input_sha256']:
    cpu['bindings']['input_sha256'][name] = sha(payload / name)
cpu['bindings']['production_policy_sha256'] = sha(consumers / 'upload/pubchem_mask.py')
cpu['diagnostic_script_sha256'] = sha(EXP / 'pubchem_preflight/diagnostic.py')
for index, (mid, rows) in enumerate(groups):
    window = cpu['windows'][index]
    target = float(np.median(rows.neutral_mass))
    window.update(query_index=index, query_id=mid, target_mass=target, target_mass_hex=target.hex())
    for receipt in [window['production_filter_receipt'], *window['main_pool']['receipts']]:
        receipt['mask_sha256'] = sha(payload / 'reference_mask.json')
        receipt['lookup_sha256'] = sha(payload / 'reference_identity_lookup.parquet')
cpu_build = dict(kernel_sha256='a' * 64, source_sha256={'diagnostic.py': cpu['diagnostic_script_sha256'],
    'parser_defer_parity_receipt.json': 'b' * 64}, dataset_manifest_sha256=sha(payload / 'launch_manifest.json'))
cpu_completion = dict(protocol='R69_CPU_PREFLIGHT_WRAPPER_V1', status='COMPLETE_VALIDATED', completed_windows=40,
    kernel_sha256=cpu_build['kernel_sha256'], source_sha256=cpu_build['source_sha256'],
    payload_manifest_sha256=cpu_build['dataset_manifest_sha256'], parser_defer_parity_receipt_sha256='b' * 64,
    gpu_used=False, models_loaded=False, answers_loaded=False, submission=False)


def cpu_gate(report):
    controller.validate_cpu_completion(cpu_completion, report, cpu_build)
    return controller.validate_cpu(report, payload)


check('cpu_coherent_synthetic_fixture', lambda: cpu_gate(cpu), False)
mutations = {
    'cpu_partial_windows_rejected': lambda value: value.update(completed_windows=39),
    'cpu_mainpool_forbidden_not_hidden_by_summary': lambda value: value['windows'][0]['main_pool']['receipts'][0].update(remaining_forbidden=1),
    'cpu_individual_unkeyable_not_hidden_by_summary': lambda value: value['windows'][0]['counts'].update(parser_valid_unkeyable=1),
    'cpu_before_selection_false_rejected': lambda value: value['windows'][0]['production_filter_receipt'].update(before_selection=False),
    'cpu_row_alignment_mismatch_rejected': lambda value: value['windows'][0]['production_filter_receipt'].update(rows_after=999),
    'cpu_duplicate_query_id_rejected': lambda value: value['windows'][1].update(query_id=value['windows'][0]['query_id']),
    'cpu_nonfinite_mass_rejected': lambda value: value['windows'][0].update(target_mass=float('nan')),
    'cpu_query_truth_mapping_claim_rejected': lambda value: value.update(query_truth_mapping_loaded=True),
    'cpu_missing_prior_alignment_rejected': lambda value: value['windows'][0]['production_filter_receipt'].update(aligned_prior_names=[]),
    'cpu_wrong_receipt_mask_rejected': lambda value: value['windows'][0]['production_filter_receipt'].update(mask_sha256='0' * 64),
    'cpu_wrong_diagnostic_source_rejected': lambda value: value.update(diagnostic_script_sha256='0' * 64),
    'cpu_missing_fallback_receipt_rejected': lambda value: value['windows'][0]['main_pool'].update(receipts=[]),
}
for name, mutate in mutations.items():
    value = deepcopy(cpu); mutate(value)
    check(name, lambda value=value: cpu_gate(value), True)

# A coherent metadata fixture based on the actual current producer/consumer schema.
# Candidate bytes are the already audited producer cache, not answers or scores.
preflight = read(consumers / 'source_preflight_build.json')
sys.path.insert(0, str(consumers / 'upload'))
cache_loader = load('engine2_resume', consumers / 'upload/engine2_resume.py')
comp = fixture_path / 'COMP'; comp.mkdir()
shutil.copyfile(consumers / 'upload/queries.parquet', comp / 'test.parquet')
shutil.copyfile(consumers / 'upload/sample.csv', comp / 'sample_submission.csv')
with patch.dict(os.environ, {'R68_ARM': 'baseline_observer'}):
    reuse = cache_loader.resume_engine2(dict(COMP=str(comp), _R68_EXECUTED_CELLS=[next(r for r in preflight['cells'] if r['cell'] == 32)]),
                                       payload=consumers / 'upload', root=fixture_path)
sample = pd.read_csv(consumers / 'upload/sample.csv', keep_default_na=False)
ids = sample.molecule_id.tolist()
final = pd.DataFrame({'molecule_id': ids, 'smiles': ['CCO'] * 40})
final.to_csv(fixture_path / 'submission.csv', index=False)
traces = [dict(query_id=mid, arm='baseline_observer', generation_audit=dict(audit_complete=True, parents=[], products=[]),
               recovered_candidates=[], generated_proposals=[]) for mid in ids]
predictions = [dict(**row, final_top25=[dict(smiles='CCO', key=chem.score_key('CCO'), rank=1)]) for row in traces]
for name, value in [('r68_engine1_trace.jsonl', traces), ('r68_predictions.jsonl', predictions)]:
    (fixture_path / name).write_text(''.join(json.dumps(row) + '\n' for row in value), encoding='utf-8')
pc_records = []
for window in cpu['windows']:
    pc_records += [deepcopy(window['production_filter_receipt']), *deepcopy(window['main_pool']['receipts'])]
channels = dict(
    main_library=dict(status='PASS', rows_before=100, removed=24, rows_after=76, remaining_forbidden=0),
    external_library=dict(status='PASS', rows_before=100, removed=24, rows_after=76, remaining_forbidden=0),
    main_pool=dict(status='PASS', remaining_forbidden=0, windows=[], candidate_checks=[]),
    analog_seeds=dict(status='PASS', remaining_forbidden=0, checks=[]),
    pubchem=dict(status='PASS', remaining_forbidden=0, records=pc_records),
    dreams=dict(status='ORIGINAL_GATE_NOT_INVOKED', remaining_forbidden=0, added=0, records=[]),
    outsiders=dict(status='PASS', remaining_forbidden_retrieved=0, rows=0),
    engine2=read(fixture_path / 'r68_engine2_mask.json'))
channels['engine2'].update(execution_mode='REUSED_SEALED_R69_SINGLE_ORIGIN', computation_executed_this_run=False, reuse_receipt=reuse)
source_map = {name: value for name, value in manifest['files'].items() if name.endswith('.py')}
integrity = dict(status='PASS_TECHNICAL_ONLY', faults=[], queries=40,
    final_sha256=sha(fixture_path / 'submission.csv'), source_sha256=manifest['source_sha256'],
    public_model_pins_verified=True, two_scorers_applied=True, source_adaptations=[],
    outcome_metrics_computed=False, sealed_reserves_opened=False, submission_requested=False)
runtime = dict(status='PASS_FULL0480_MASKED_INTEGRATION', arm='baseline_observer', n_queries=40, n_spectra=137,
    payload_manifest_sha256=build['manifest_sha256'], source_sha256=manifest['source_sha256'],
    query_sha256=sha(consumers / 'upload/queries.parquet'), mask_sha256=manifest['mask_sha256'],
    sample_sha256=sha(consumers / 'upload/sample.csv'), lookup_sha256=sha(consumers / 'upload/reference_identity_lookup.parquet'),
    answers_loaded=False, submission=False, full_integrity=integrity, channels=channels,
    runtime_source_sha256=source_map, original_public_ranker_refit_executed_this_run=False,
    new_experimental_training=False, research_only=True, submission_eligibility_established=False,
    upstream_ranker_generation_provenance_fully_resolved=False, engine2_reuse=reuse,
    weights_unchanged=True, prior_weights_unchanged=True, engine2_execution_mode='REUSED_SEALED_R69_SINGLE_ORIGIN')
write(fixture_path / 'r68_runtime_audit.json', runtime)
write(fixture_path / 'r68_executed_frozen_cells.json', preflight['cells'])
write(fixture_path / 'r68_source_preflight.json', preflight)
write(fixture_path / 'r68_executed_sources.json', dict(arm='baseline_observer', payload_manifest_sha256=build['manifest_sha256'], payload_source_sha256=source_map))
write(fixture_path / 'r68_main_mask.json', dict(status='PASS_ENGINE1_ONLY', **{name: channels[name] for name in ('main_library', 'external_library', 'main_pool', 'analog_seeds')}))
write(fixture_path / 'r68_legacy_integrity.json', integrity)
for name in ('r68_pubchem_source_patch.json', 'r68_backfill_source_patch.json', 'r68_frozen_recovery_check.json', 'v43_execution_receipt.json'):
    write(fixture_path / name, {'synthetic_for_metadata_test_only': True})
for name in ('neural_candidate_features.parquet', 'frozen_candidate_evidence.parquet', 'outsider_evidence.parquet'):
    pd.DataFrame({'synthetic_empty': []}).to_parquet(fixture_path / name, index=False)
pd.DataFrame({'molecule_id': ids, 'dreams_added': [0] * 40}).to_csv(fixture_path / 'candidate_audit.csv', index=False)
done = dict(status='COMPLETE_FULL0480_MASKED_ARM', arm='baseline_observer', queries=40, n_spectra=137,
            research_only=True, labels_loaded=False, submission=False, engine2_computation_executed_this_run=False,
            source_sha256=manifest['source_sha256'], training=False,
            submission_eligibility_established=False, upstream_ranker_generation_provenance_fully_resolved=False,
            scope='R69_FRESH40_FULL0480_RETRIEVAL_WITHDRAWAL_CONFIRMATION_RESEARCH',
            engine2_execution_mode='REUSED_SEALED_R69_SINGLE_ORIGIN', engine2_cache_sha256=reuse['cache_sha256'],
            files={p.relative_to(fixture_path).as_posix(): sha(p) for p in fixture_path.rglob('*') if p.is_file() and 'COMP' not in p.parts})
write(fixture_path / 'r68_complete.json', done)
check('consumer_coherent_synthetic_metadata_fixture', lambda: controller.validate_consumer(fixture_path, 'baseline_observer', build), False)
for name, filename, mutate in [
    ('consumer_empty_committed_files_rejected', 'r68_complete.json', lambda value: value.update(files={})),
    ('consumer_wrong_runtime_arm_rejected', 'r68_runtime_audit.json', lambda value: value.update(arm='mass_delta_only')),
    ('consumer_partial_channels_rejected', 'r68_runtime_audit.json', lambda value: value.update(channels={})),
    ('consumer_false_ranker_execution_rejected', 'r68_runtime_audit.json', lambda value: value.update(original_public_ranker_refit_executed_this_run=True)),
    ('consumer_false_training_provenance_rejected', 'r68_runtime_audit.json', lambda value: value.update(upstream_ranker_generation_provenance_fully_resolved=True)),
]:
    original = (fixture_path / filename).read_bytes(); original_done = (fixture_path / 'r68_complete.json').read_bytes()
    value = read(fixture_path / filename); mutate(value); write(fixture_path / filename, value)
    if filename != 'r68_complete.json':
        coherent = read(fixture_path / 'r68_complete.json'); coherent['files'][filename] = sha(fixture_path / filename)
        write(fixture_path / 'r68_complete.json', coherent)
    check(name, lambda: controller.validate_consumer(fixture_path, 'baseline_observer', build), True)
    (fixture_path / filename).write_bytes(original); (fixture_path / 'r68_complete.json').write_bytes(original_done)

assert sha(controller_path) == controller_sha, 'Controller changed during review; rerun against final bytes'
report = dict(utc=datetime.now(timezone.utc).isoformat(),
    status='PASS_FOCUSED_GATE_REJECTIONS' if all(row['passed'] for row in records) else 'BLOCKED_GATE_REJECTIONS',
    controller_sha256=controller_sha, reviewer_sha256=sha(Path(__file__)), checks=records,
    failures=[row['name'] for row in records if not row['passed']],
    scope='Pure CPU/consumer receipt-gate mutations; no coordinator execution or network.',
    actual_full_consumer_output_available=False, numerical_predictions_tested=False,
    real_CPU_window_run_claimed=False, query_truth_mapping_or_labels_read=False,
    query_metadata_read=True, GPU=False, network=False)
write(CHECKS / 'BOUNDED_HANDOFF_GATE_REVIEW.json', report)
print(json.dumps(report, indent=2))
assert fixture_path.resolve().parent == CHECKS.resolve() and fixture_path.name.startswith('bounded_fixture_')
shutil.rmtree(fixture_path)
sys.exit(0 if all(row['passed'] for row in records) else 1)
