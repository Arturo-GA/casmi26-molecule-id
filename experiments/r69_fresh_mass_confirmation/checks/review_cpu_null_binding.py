"""Exact R69 diagnostic metadata inheritance proof; no catalogue recomputation."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
from datetime import datetime, timezone
from copy import deepcopy
from types import ModuleType
import ast, hashlib, importlib.util, json, sys
import numpy as np
CHECKS = Path(__file__).resolve().parent
EXP = CHECKS.parent
OUT = EXP / 'pubchem_preflight/output_v1'
BUILD = EXP / 'pubchem_preflight/revisions/v2/BUILD.json'
KERNEL = EXP / 'pubchem_preflight/revisions/v2/launch/kernel.py'
PAYLOAD = EXP / 'upload'
REPORT_SHA = '3f29cddeccb2d38649f2be235abd732ba7e12ba52e42a5457020a36b4bbb0d2a'
COMPLETE_SHA = 'a6cde4a45d088d5cc414c2a294410bd696f860fb5d4fe23280bc331072ac6189'
KERNEL_SHA = 'c2544d9c50720ca9fd8530453ae889e7d827a980bc095dda4961e88e87d0374e'
DIAG_SHA = 'e08e842b7f66d976fde524c41f8df619f9fbcbf1bbab8b949bfc2ac0809ca70e'
POLICY_SHA = '40bb88d743a28bc220ddb6a0e7e70a300c69fd16b9affb8afa26c5d675d4610a'
MASK_SHA = 'bd5467c3ab30c116e243c9d808b1de93bb55d578898489ba2f12eb0e2b7b06cf'
LOOKUP_SHA = '226de34b0f85317a3c40bcd73ad5167f72af24775f717d23a44d02e157c1cdf9'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def literal(tree, name):
    values = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
              and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name]
    assert len(values) == 1
    return values[0]


def profile(report):
    assert report['status'] == 'COMPLETE_CPU_DIAGNOSIS' and report['validation_gate_passed'] is True
    assert report['completed_windows'] == report['expected_windows'] == 40
    assert len(report['windows']) == 40 and report['remaining_indices'] == [] and report['error'] is None
    receipts = [receipt for window in report['windows'] for receipt in [window['production_filter_receipt'], *window['main_pool']['receipts']]]
    assert len(receipts) == 80
    for receipt in receipts:
        assert 'mask_sha256' in receipt and 'lookup_sha256' in receipt
        assert receipt['mask_sha256'] is None and receipt['lookup_sha256'] is None, 'Only the authentic all-null pair profile is admissible'
    return receipts


assert sha(OUT / 'r69_pubchem_preflight.json') == REPORT_SHA
assert sha(OUT / 'r69_cpu_complete.json') == COMPLETE_SHA
assert sha(KERNEL) == KERNEL_SHA
assert sha(PAYLOAD / 'reference_mask.json') == MASK_SHA
assert sha(PAYLOAD / 'reference_identity_lookup.parquet') == LOOKUP_SHA
report, complete, build = read(OUT / 'r69_pubchem_preflight.json'), read(OUT / 'r69_cpu_complete.json'), read(BUILD)
assert complete['report_sha256'] == REPORT_SHA and complete['kernel_sha256'] == build['kernel_sha256'] == KERNEL_SHA
assert complete['source_sha256'] == build['source_sha256']
assert complete['status'] == 'COMPLETE_VALIDATED' and complete['completed_windows'] == 40
assert report['diagnostic_script_sha256'] == complete['source_sha256']['diagnostic.py'] == DIAG_SHA
assert report['bindings']['production_policy_sha256'] == complete['source_sha256']['pubchem_mask.py'] == POLICY_SHA
assert complete['payload_manifest_sha256'] == report['bindings']['payload_manifest_sha256'] == build['dataset_manifest_sha256'] == sha(PAYLOAD / 'launch_manifest.json')
for name, expected in report['bindings']['input_sha256'].items():
    assert sha(PAYLOAD / name) == expected
kernel_tree = ast.parse(KERNEL.read_text(encoding='utf-8'))
sources = literal(kernel_tree, 'SOURCES')
source_pins = literal(kernel_tree, 'SOURCE_SHA256')
assert source_pins == complete['source_sha256']
assert literal(kernel_tree, 'RESUME_REPORT_SHA256') is None and report['prior_report_sha256'] is None
for name, text in sources.items():
    assert digest(text.encode()) == source_pins[name]
assert sources['diagnostic.py'] == (EXP / 'pubchem_preflight/diagnostic.py').read_text(encoding='utf-8')
assert digest(sources['pubchem_mask.py'].encode()) == sha(EXP / 'consumers/upload/pubchem_mask.py')
diag_tree = ast.parse(sources['diagnostic.py'])
main = next(node for node in diag_tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
mask_assignments = [node for node in ast.walk(main) if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == 'mask' for target in node.targets)]
assert len(mask_assignments) == 1
call = mask_assignments[0].value
assert isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == 'RetrievalMask'
assert isinstance(call.func.value, ast.Name) and call.func.value.id == 'masks'
assert len(call.args) == 1 and isinstance(call.args[0], ast.Name) and call.args[0].id == 'payload'
for function in ('filter_bundle', 'pool_reference_indices'):
    calls = [node for node in ast.walk(main) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr == function and isinstance(node.func.value, ast.Name) and node.func.value.id == 'policy']
    assert len(calls) == 1
    assert [keyword.arg for keyword in calls[0].keywords].count('mask') == 1
    mask_arg = next(keyword.value for keyword in calls[0].keywords if keyword.arg == 'mask')
    assert isinstance(mask_arg, ast.Name) and mask_arg.id == 'mask'
assert not any(isinstance(node, ast.Attribute) and node.attr == '_MASK' for node in ast.walk(diag_tree))
policy_tree = ast.parse(sources['pubchem_mask.py'])
assert literal(policy_tree, '_MASK') is None
record = next(node for node in policy_tree.body if isinstance(node, ast.FunctionDef) and node.name == '_record')
assert any(isinstance(node, ast.Name) and node.id == '_MASK' for node in ast.walk(record))
assert all(argument.arg != 'mask' for argument in record.args.args + record.args.kwonlyargs)
receipts = profile(report)
assert all(value == 0 for value in report['scientific_policy_faults'].values())
for field in ('answers_loaded', 'query_truth_mapping_loaded', 'models_loaded', 'gpu_used', 'predictions_generated', 'submission', 'scientific_policy_changed'):
    assert report[field] is False

# Execute only exact helper/preflight functions over a two-row synthetic window.
policy = ModuleType('r69_binding_policy_review')
exec(compile(sources['pubchem_mask.py'], 'frozen_policy_source', 'exec'), policy.__dict__)
assert policy._MASK is None
policy.preflight_pubchem_sources(PAYLOAD / 'public_0480.ipynb')
assert policy._MASK is None


class FakeExplicitMask:
    report = {'mask_sha256': MASK_SHA, 'lookup_sha256': LOOKUP_SHA}
    def forbidden(self, smiles, raw_key=''):
        return smiles == 'CCO'


mask = FakeExplicitMask()
results = []
for ambient in (None, mask):
    policy._MASK = ambient
    rows = []
    selected, priors = policy.filter_bundle(['CCO', 'CC'], {'lp': np.array([7.0, 3.0])}, mask=mask, sink=rows.append)
    pids = policy.pool_reference_indices(np.array([100.0, 100.0001]), np.array(['CCO', 'CC']), np.array(['x', 'y']),
                                         100.0, mask=mask, sink=rows.append)
    assert selected == ['CC'] and priors['lp'].tolist() == [3.0] and pids.tolist() == [1]
    expected = (None, None) if ambient is None else (MASK_SHA, LOOKUP_SHA)
    assert all((row['mask_sha256'], row['lookup_sha256']) == expected for row in rows)
    results.append((selected, priors['lp'].tolist(), pids.tolist()))
assert results[0] == results[1]

tests = []
profile(report); tests.append({'case': 'authentic_exact_all_null_profile', 'status': 'PASS'})
for name, modify in (
    ('wrong_nonnull_mask', lambda row: row.update(mask_sha256='0' * 64)),
    ('mixed_correct_pair', lambda row: row.update(mask_sha256=MASK_SHA, lookup_sha256=LOOKUP_SHA)),
    ('half_null_pair', lambda row: row.update(mask_sha256=MASK_SHA)),
    ('missing_mask_field', lambda row: row.pop('mask_sha256')),
):
    bad = deepcopy(report); modify(bad['windows'][0]['production_filter_receipt'])
    try: profile(bad)
    except AssertionError: tests.append({'case': name, 'status': 'PASS_REJECTED'})
    else: raise AssertionError('Invalid metadata profile admitted: ' + name)
for name, value, expected in (
    ('mutated_kernel', KERNEL.read_bytes() + b'\n', KERNEL_SHA),
    ('mutated_report', canonical(dict(report, validation_gate_passed=False)), REPORT_SHA),
    ('mutated_diagnostic', sources['diagnostic.py'].encode() + b'\n', DIAG_SHA),
):
    assert digest(value) != expected
    tests.append({'case': name, 'status': 'PASS_HASH_REJECTED'})

# All strict original gates pass in an ephemeral view with ONLY the two absent
# metadata fields inherited. This is a proof, not an edited output/certificate.
original_controller = EXP / 'bounded_handoff.py'
assert sha(original_controller) == '941e3cb0d30b11012daddc8009302f3effd9f1f0ed7e0337c5de4706dc9cf0d7'
spec = importlib.util.spec_from_file_location('r69_original_strict_gate', original_controller)
controller = importlib.util.module_from_spec(spec); spec.loader.exec_module(controller)
controller.validate_cpu_completion(complete, report, build)
effective = deepcopy(report)
for window in effective['windows']:
    for row in [window['production_filter_receipt'], *window['main_pool']['receipts']]:
        row['mask_sha256'] = MASK_SHA; row['lookup_sha256'] = LOOKUP_SHA
controller.validate_cpu(effective, PAYLOAD)
roundtrip = deepcopy(effective)
for window in roundtrip['windows']:
    for row in [window['production_filter_receipt'], *window['main_pool']['receipts']]:
        row['mask_sha256'] = None; row['lookup_sha256'] = None
assert roundtrip == report
assert sha(OUT / 'r69_pubchem_preflight.json') == REPORT_SHA and sha(OUT / 'r69_cpu_complete.json') == COMPLETE_SHA
evidence = dict(utc=datetime.now(timezone.utc).isoformat(), status='PASS_EXACT_NULL_BINDING_SOURCE_REVIEW',
    report_sha256=REPORT_SHA, report_canonical_sha256=digest(canonical(report)), completion_sha256=COMPLETE_SHA,
    kernel_sha256=KERNEL_SHA, diagnostic_sha256=DIAG_SHA, policy_sha256=POLICY_SHA,
    build_sha256=sha(BUILD), source_sha256=source_pins,
    payload_manifest_sha256=complete['payload_manifest_sha256'], input_sha256=report['bindings']['input_sha256'],
    mask_sha256=MASK_SHA, lookup_sha256=LOOKUP_SHA, receipt_count=80, null_pair_count=80,
    diagnostic_uses_exact_explicit_mask_for_both_filters=True,
    record_helper_reads_only_unset_ambient_mask=True,
    tiny_explicit_mask_and_ambient_binding_predictions_identical=True,
    other_strict_gates_pass_in_metadata_only_ephemeral_view=True,
    original_report_modified=False, metadata_only_fields_examined=160,
    full_catalogue_rerun=False, labels_read=False, GPU=False, network=False,
    tests=tests, review_script_sha256=sha(Path(__file__)),
    recommendation='Allow a supplemental certificate ONLY for these exact report/completion/kernel/source/input hashes and the authentic80-null-pair profile; reject wrong nonnull/mixed/missing fields. Keep ordinary strict validation unchanged.',
    limits=['No new inference or scientific validation.', 'Certificate must not claim previously missing receipt hashes were actually emitted.',
            'Upstream training provenance remains unresolved.', 'Actual GPU consumers still require fresh own runtime receipts.'])
(CHECKS / 'CPU_NULL_BINDING_SOURCE_REVIEW.json').write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')
print(json.dumps({key: evidence[key] for key in ('status', 'report_sha256', 'report_canonical_sha256', 'receipt_count', 'null_pair_count', 'original_report_modified', 'tests')}, indent=2))
