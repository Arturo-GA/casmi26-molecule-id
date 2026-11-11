"""Actual report plus certificate rejection tests; no remote actions or labels."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
from datetime import datetime, timezone
from copy import deepcopy
import ast, hashlib, importlib.util, json
CHECKS = Path(__file__).resolve().parent
EXP = CHECKS.parent
OUT = EXP / 'pubchem_preflight/output_v1'


def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def canonical(value): return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


source = EXP / 'bounded_handoff_v2.py'
source_sha = sha(source)
spec = importlib.util.spec_from_file_location('r69_v2_certificate_gate_review', source)
controller = importlib.util.module_from_spec(spec); spec.loader.exec_module(controller)
report_path = OUT / 'r69_pubchem_preflight.json'
complete_path = OUT / 'r69_cpu_complete.json'
report, complete = read(report_path), read(complete_path)
report_sha, complete_sha = sha(report_path), sha(complete_path)
proof = read(CHECKS / 'CPU_NULL_BINDING_SOURCE_REVIEW.json')
external = read(EXP / 'pubchem_preflight/checks/CPU_ACTUAL_AUDIT.json')
build = read(EXP / 'pubchem_preflight/revisions/v2/BUILD.json')
assert proof['status'] == 'PASS_EXACT_NULL_BINDING_SOURCE_REVIEW'
assert external['status'] == 'PASS_REAL40_WITH_EXACT_NULL_RECEIPT_PROVENANCE_EXCEPTION'
for value in (proof, external):
    assert value['report_sha256'] == report_sha and value['completion_sha256'] == complete_sha
    assert value['kernel_sha256'] == complete['kernel_sha256']
certificate = {key: proof[key] for key in ('report_sha256', 'report_canonical_sha256', 'completion_sha256',
    'kernel_sha256', 'diagnostic_sha256', 'policy_sha256', 'payload_manifest_sha256', 'input_sha256',
    'mask_sha256', 'lookup_sha256', 'receipt_count', 'null_pair_count')}
certificate.update(status='PASS_EXACT_R69_CPU_RECEIPT_BINDING_INHERITANCE',
    binding_mode='INHERITED_FROM_EXACT_DIAGNOSTIC_EXPLICIT_MASK', original_report_modified=False,
    independent_reviews=[
        {'path': 'checks/CPU_NULL_BINDING_SOURCE_REVIEW.json', 'sha256': sha(CHECKS / 'CPU_NULL_BINDING_SOURCE_REVIEW.json')},
        {'path': 'pubchem_preflight/checks/CPU_ACTUAL_AUDIT.json', 'sha256': sha(EXP / 'pubchem_preflight/checks/CPU_ACTUAL_AUDIT.json')},
    ])
certificate_path = CHECKS / 'CPU_RECEIPT_BINDING_CERTIFICATE.json'
assert certificate_path.is_file(), 'Final certificate must exist before launch review'
actual_certificate = read(certificate_path)
for key, value in certificate.items():
    if key == 'independent_reviews':
        assert {row['path']: row['sha256'] for row in actual_certificate[key]} == {row['path']: row['sha256'] for row in value}
    else:
        assert actual_certificate[key] == value, 'Final certificate differs from independently verified chain: ' + key
certificate = actual_certificate
certificate_sha = sha(certificate_path)
assert certificate['completion_sha256'] == complete_sha and certificate['kernel_sha256'] == complete['kernel_sha256']
assert canonical(report) == certificate['report_canonical_sha256']
results = []


def case(name, function, reject):
    try: function()
    except (AssertionError, KeyError, ValueError) as error:
        rejected = True; reason = type(error).__name__
    else: rejected = False; reason = None
    results.append(dict(case=name, status='PASS' if rejected == reject else 'FAIL',
                        expected='REJECT' if reject else 'ACCEPT', observed='REJECT' if rejected else 'ACCEPT', error_type=reason))


def gate(data=report, cert=certificate, completion=complete):
    controller.validate_cpu_completion(completion, data, build)
    return controller.validate_cpu(data, EXP / 'upload', binding_certificate=cert)


case('strict_default_rejects_authentic_missing_receipt_hashes', lambda: gate(cert=None), True)
case('exact_original_report_and_explicit_certificate_pass', lambda: gate(), False)
for name, mutate in (
    ('wrong_nonnull_receipt_hash', lambda r: r['windows'][0]['production_filter_receipt'].update(mask_sha256='0' * 64)),
    ('mixed_correct_receipt_hashes', lambda r: r['windows'][0]['production_filter_receipt'].update(mask_sha256=certificate['mask_sha256'], lookup_sha256=certificate['lookup_sha256'])),
    ('half_null_receipt_pair', lambda r: r['windows'][0]['production_filter_receipt'].update(mask_sha256=certificate['mask_sha256'])),
    ('missing_receipt_field', lambda r: r['windows'][0]['production_filter_receipt'].pop('lookup_sha256')),
    ('unrelated_report_mutation', lambda r: r.update(current_run_rows_inspected=r['current_run_rows_inspected'] + 1)),
    ('changed_global_mask_binding', lambda r: r['bindings']['input_sha256'].update({'reference_mask.json': '0' * 64})),
):
    changed = deepcopy(report); mutate(changed)
    case(name, lambda changed=changed: gate(data=changed), True)
    if name in ('wrong_nonnull_receipt_hash', 'mixed_correct_receipt_hashes', 'half_null_receipt_pair', 'missing_receipt_field'):
        # Even an altered claimed canonical pin must not admit another profile.
        forged = deepcopy(certificate); forged['report_canonical_sha256'] = canonical(changed)
        case(name + '_with_forged_canonical_claim', lambda changed=changed, forged=forged: gate(data=changed, cert=forged), True)
for name, field, value in (
    ('wrong_certificate_mask', 'mask_sha256', '0' * 64),
    ('wrong_certificate_lookup', 'lookup_sha256', '0' * 64),
    ('wrong_certificate_report', 'report_sha256', '0' * 64),
    ('wrong_certificate_canonical', 'report_canonical_sha256', '0' * 64),
    ('wrong_certificate_diagnostic', 'diagnostic_sha256', '0' * 64),
    ('wrong_certificate_policy', 'policy_sha256', '0' * 64),
    ('wrong_certificate_payload', 'payload_manifest_sha256', '0' * 64),
    ('wrong_certificate_count', 'receipt_count', 79),
    ('certificate_falsely_claims_report_modified', 'original_report_modified', True),
):
    changed = deepcopy(certificate); changed[field] = value
    case(name, lambda changed=changed: gate(cert=changed), True)
for name, mutate in (
    ('mutated_executed_kernel_binding', lambda r: r.update(kernel_sha256='0' * 64)),
    ('mutated_executed_diagnostic_binding', lambda r: r['source_sha256'].update({'diagnostic.py': '0' * 64})),
    ('mutated_completion_payload', lambda r: r.update(payload_manifest_sha256='0' * 64)),
):
    changed = deepcopy(complete); mutate(changed)
    case(name, lambda changed=changed: gate(completion=changed), True)

old_tree = ast.parse((EXP / 'bounded_handoff.py').read_text(encoding='utf-8'))
new_tree = ast.parse(source.read_text(encoding='utf-8'))
def function(tree, name): return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
unchanged = []
for name in ('validate_cpu_completion', 'validate_consumer', 'fetch'):
    assert ast.dump(function(old_tree, name), include_attributes=False) == ast.dump(function(new_tree, name), include_attributes=False)
    unchanged.append(name)
assert sha(report_path) == report_sha and sha(complete_path) == complete_sha
assert sha(source) == source_sha
result = dict(utc=datetime.now(timezone.utc).isoformat(),
    status='PASS_EXACT_CPU_CERTIFICATE_V2_REGRESSIONS' if all(r['status'] == 'PASS' for r in results) else 'FAIL_CERTIFICATE_V2_REGRESSIONS',
    controller_sha256=source_sha, test_sha256=sha(Path(__file__)), cases=results,
    actual_report_sha256=report_sha, actual_report_canonical_sha256=canonical(report), actual_completion_sha256=complete_sha,
    independent_source_review_sha256=sha(CHECKS / 'CPU_NULL_BINDING_SOURCE_REVIEW.json'),
    external_review_sha256=sha(EXP / 'pubchem_preflight/checks/CPU_ACTUAL_AUDIT.json'),
    unchanged_functions=unchanged, original_outputs_modified=False, certificate_is_provisional_in_memory=False,
    certificate_sha256=certificate_sha,
    full_catalogue_recomputed=False, GPU=False, network=False, labels_opened=False,
    actual_consumer_runs_validated=False,
    limits=['Only exact metadata inheritance validated; GPU consumer receipts remain independently strict.',
            'New coordinator config must pin the final certificate and both source reviews.',
            'No restart of the stopped v1 coordinator and no repetition of CPU catalogue computation.'])
(CHECKS / 'CPU_CERTIFICATE_V2_REGRESSIONS.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps({key: result[key] for key in ('status', 'controller_sha256', 'cases', 'original_outputs_modified')}, indent=2))
assert all(r['status'] == 'PASS' for r in results)
