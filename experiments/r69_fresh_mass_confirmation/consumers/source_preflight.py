"""Validate real R69 consumer sources/cache before weights or GPU work."""
import ast
import base64
import hashlib
import json
import platform
from pathlib import Path

SOURCE_SHA = 'dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
FROZEN_SHA = 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(payload, receipt_path=None):
    from engine2_mask import patch_validation_cell48, FUNCTION_PINS
    from engine2_resume import make_resume_cell32, validate_cache, FREEZE_SHA256
    from pubchem_mask import patch_pubchem_cell, patch_backfill_cell, preflight_pubchem_sources
    from runner_patch import patched_runner

    source = Path(payload) / 'public_0480.ipynb'
    assert digest(source.read_bytes()) == SOURCE_SHA, 'Unpinned outer source'
    outer = json.loads(source.read_text(encoding='utf-8'))
    values = {}
    for node in ast.parse(''.join(outer['cells'][11]['source'])).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in ('MODULES', 'MODULE_SHA256', 'FROZEN_B64', 'FROZEN_SHA256'):
            values[target.id] = ast.literal_eval(node.value)
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == 'MODULES':
            values['MODULES'][ast.literal_eval(target.slice)] = ast.literal_eval(node.value)
    assert set(values) == {'MODULES', 'MODULE_SHA256', 'FROZEN_B64', 'FROZEN_SHA256'}
    assert set(values['MODULES']) == set(values['MODULE_SHA256'])
    for name, text in values['MODULES'].items():
        assert digest(text.encode()) == values['MODULE_SHA256'][name], name
    frozen_bytes = base64.b64decode(values['FROZEN_B64'], validate=True)
    assert values['FROZEN_SHA256'] == digest(frozen_bytes) == FROZEN_SHA
    frozen = json.loads(frozen_bytes)
    compiled = []
    cached = validate_cache(payload)
    # This specific sealed producer has no empty Engine2 lists. Retaining the
    # original cell50 subset/export contract is safe only while this holds.
    assert len(cached['lists'])==40 and all(v['smiles'] for v in cached['lists'].values()), 'R69 sealed Engine2 all40 prerequisite'
    assert sum(len(v['smiles']) for v in cached['lists'].values())==1387
    for number, operation in ((32, make_resume_cell32), (34, patch_pubchem_cell), (48, patch_backfill_cell), (50, lambda text:text)):
        original = ''.join(frozen['cells'][number]['source'])
        patched = operation(original)
        if number == 48:
            patched = patch_validation_cell48(patched)
        compile(patched, f'pipeline_cell_{number}', 'exec')
        compiled.append(dict(cell=number, original_sha256=digest(original.encode()),
                             executed_sha256=digest(patched.encode())))
    runner = patched_runner(values['MODULES']['runner.py'])
    compile(runner, 'runner.py', 'exec')
    pubchem = preflight_pubchem_sources(source)
    result = dict(status='PASS_REAL_EMBEDDED_SOURCE_PREFLIGHT', python=platform.python_version(),
                  source_sha256=SOURCE_SHA, frozen_sha256=FROZEN_SHA,
                  cells=compiled, patched_runner_sha256=digest(runner.encode()),
                  engine2_function_pins=FUNCTION_PINS, pubchem=pubchem,
                  engine2_execution_mode='REUSED_SEALED_R69_SINGLE_ORIGIN',
                  engine2_reuse=dict(cache_freeze_sha256=FREEZE_SHA256,
                      cache_sha256=cached['freeze']['shared_cache_sha256'],
                      original_cell32_sha256=cached['original_cell_sha256'],
                      cached_computation_cell32_sha256=cached['computation_cell_sha256'],
                      actual_loader_sha256=cached['loader_sha256'],
                      computation_payload_manifest_sha256=cached['freeze']['payload_manifest_sha256'],
                      origin_notebook=cached['origin']['origin'],origin_version=cached['origin']['version'],
                      computation_executed_this_run=False,
                      single_computation=True,cross_run_equality_tested=False),
                  cell50_policy='ORIGINAL_SOURCE_UNCHANGED_ALL40_NONEMPTY_SEALED',
                  research_only=True,submission_eligibility_established=False,
                  labels_loaded=False, data_loaded=True,query_data_loaded=False,
                  cache_metadata_loaded=True,query_spectra_loaded=False,
                  cached_predictions_loaded=True,numerical_prediction_execution=False,
                  weights_loaded=False,gpu_used=False)
    if receipt_path is not None:
        Path(receipt_path).write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result
