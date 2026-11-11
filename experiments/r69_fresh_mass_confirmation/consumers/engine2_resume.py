"""Reuse R69's single sealed producer; never recompute/refit Engine2 here."""
from __future__ import annotations
import ast, base64, hashlib, json, os, shutil
from pathlib import Path
from typing import Any

FREEZE_SHA256 = '37aec0735e92ebd509a9e7c80a9fab273c47955ad901fcfb68c92bcae04ea752'
ORIGINAL_CELL32_SHA256 = '90af83b179e38273c2a3e7f6bd6719f3dabc062404f87c06b09664926f5a519e'
COMPUTATION_CELL32_SHA256 = '247e39f9c005151a320588c75c54eca80be5c4f4238776c06347af6991e9c1ff'
SOURCE_SHA256 = 'dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
FROZEN_SHA256 = 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'
PRODUCER_SHA256 = '5ea1a8af786443665808c5784940dc5ca66855513d4f27af555c4fa2b0e19015'
PRODUCER_COMPLETE_SHA256 = '5f16f7c372c957d1757a6653d8686d0d5d9e22ee054a998c131d1818191ef987'
PRODUCER_MANIFEST_SHA256 = '05d8b54d7a0309401ec08b73400dbc47c9c43d2bdc934f54ce72ecc02245b72d'
PRODUCER_GATE_SHA256 = '0518f711b62161e2a2a6c329a8382a8250340834733c70c1930e6ae42411b907'
CACHE_FILES = {
    'eng_lists.json': 'engine2_cached_lists.json',
    'r68_engine2_mask.json': 'engine2_cached_mask.json',
    'engine2_source_preflight.json': 'engine2_cached_preflight.json',
    'engine2_executed_cells.json': 'engine2_cached_cells.json',
    'engine2_inputs.json': 'engine2_cached_inputs.json',
    'engine2_query_input_audit.json': 'engine2_cached_query_audit.json',
    'engine2_asset_bindings.json': 'engine2_cached_assets.json',
    'engine2_child.log': 'engine2_cached_child.log',
    'eng/casmi_engine.py': 'engine2_cached_casmi_engine.py',
    'eng/pv.py': 'engine2_cached_pv.py',
    'eng/pv_fp.py': 'engine2_cached_pv_fp.py',
    'eng/eng_runner.py': 'engine2_cached_runner.py',
    'engine2_complete.json': 'engine2_origin_complete.json',
    'OUTPUT_FREEZE.json': 'engine2_origin_output_freeze.json',
    'producer/launch_manifest.json': 'engine2_origin_manifest.json',
    'producer/engine2_producer.py': 'engine2_origin_producer.py',
    'producer/producer_preflight.py': 'engine2_origin_preflight_source.py',
    'producer/launch_receipt.json': 'engine2_origin_launch.json',
    'producer/BUILD.json': 'engine2_origin_build.json',
    'producer/PRODUCER_TECHNICAL_GATE.json': 'engine2_origin_gate.json',
}


def sha(path: str | Path) -> str:
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def original_cell(payload: str | Path) -> str:
    path = Path(payload) / 'public_0480.ipynb'
    assert sha(path) == SOURCE_SHA256, 'Unpinned public notebook'
    notebook = read(path)
    node = next(node for node in ast.parse(''.join(notebook['cells'][11]['source'])).body
                if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'FROZEN_B64' for target in node.targets))
    raw = base64.b64decode(ast.literal_eval(node.value), validate=True)
    assert hashlib.sha256(raw).hexdigest() == FROZEN_SHA256, 'Unpinned inner notebook'
    return ''.join(json.loads(raw)['cells'][32]['source'])


def replacement_cell(original: str) -> str:
    """Replace only pinned cell32; record loader distinct from its producer."""
    assert text_sha(original) == ORIGINAL_CELL32_SHA256, 'Unpinned original Engine2 cell'
    from engine2_mask import patch_engine_cell
    computation = patch_engine_cell(original)
    anchor = "assert ENG, 'R68 Engine2 channel failed or returned no lists'"
    assert computation.count(anchor) == 1
    computation = computation.replace(anchor, "assert 'rr' in globals() and rr.returncode==0, 'Engine2 subprocess failed'")
    computation += ("\nfrom engine2_mask import audit_engine2_coverage as _r69_coverage\n"
                    "_R69_ENGINE2_COVERAGE=_r69_coverage({'te':_te,'ENG':ENG},'/kaggle/working/r68_engine2_mask.json')\n"
                    "assert _R69_ENGINE2_COVERAGE['queries']==40\n")
    assert text_sha(computation) == COMPUTATION_CELL32_SHA256, 'Producer computation contract changed'
    loader = ("# R69: reuse one sealed producer; Engine2 inference/refit does not run here.\n"
              "import os as _r68_resume_os\n"
              "from engine2_resume import resume_engine2 as _r68_resume_engine2\n"
              "_R68_ENGINE2_REUSE = _r68_resume_engine2(globals(), payload=_r68_resume_os.environ['R68_PAYLOAD'], root='/kaggle/working')\n")
    compile(loader, 'r69_engine2_single_origin_loader', 'exec')
    assert text_sha(loader) != COMPUTATION_CELL32_SHA256
    return loader


make_resume_cell32 = replacement_cell


def validate_cache(payload: str | Path) -> dict[str, Any]:
    """Read frozen provenance/candidate metadata only; no model or answer data."""
    payload = Path(payload)
    assert sha(payload / 'engine2_cache_freeze.json') == FREEZE_SHA256, 'Unpinned Engine2 cache freeze'
    freeze = read(payload / 'engine2_cache_freeze.json')
    assert freeze['status'] == 'PASS_SINGLE_ORIGIN_ENGINE2_CACHE_FREEZE' and freeze['experiment'] == 'R69'
    assert freeze['origin_count'] == 1 and freeze['single_computation'] is True
    assert freeze['cross_run_equality_tested'] is False and freeze['selection_by_outcome'] is False
    assert 'arms' not in freeze and 'comparison' not in freeze
    assert freeze['answers_loaded'] is False and freeze['query_truth_mapping_loaded'] is False
    assert freeze['research_only'] is True and freeze['submission_eligibility_claimed'] is False
    assert freeze['upstream_training_generation_provenance_resolved'] is False
    assert freeze['cache_files'] == CACHE_FILES
    assert freeze['source_sha256'] == SOURCE_SHA256 and freeze['frozen_sha256'] == FROZEN_SHA256
    assert freeze['computed_queries'] == 40 and freeze['spectra'] == 137 and freeze['candidates_in_export'] == 1387
    for name, key in (('public_0480.ipynb', 'source_sha256'), ('queries.parquet', 'query_sha256'),
                      ('sample.csv', 'sample_sha256'), ('reference_mask.json', 'mask_sha256'),
                      ('reference_identity_lookup.parquet', 'lookup_sha256')):
        assert sha(payload / name) == freeze[key], 'Cache input mismatch: ' + name
    origin = freeze['origin']
    assert origin['origin'] == 'jarturo/casmi26-r69-fresh-engine2-producer' and origin['version'] == 1
    assert origin['source_cell32_sha256'] == COMPUTATION_CELL32_SHA256 and origin['producer_sha256'] == PRODUCER_SHA256
    assert origin['complete_sha256'] == freeze['producer_complete_sha256'] == PRODUCER_COMPLETE_SHA256
    assert origin['manifest_sha256'] == freeze['payload_manifest_sha256'] == PRODUCER_MANIFEST_SHA256
    assert freeze['producer_technical_gate_sha256'] == PRODUCER_GATE_SHA256
    assert origin['public_ranker_refit_executed'] and origin['engine1_not_started'] and origin['pubchem_not_started']
    assert set(origin['files']) == set(CACHE_FILES)
    for original, flat in CACHE_FILES.items():
        assert sha(payload / flat) == origin['files'][original], 'Cached artifact changed: ' + flat
    complete = read(payload / CACHE_FILES['engine2_complete.json'])
    manifest = read(payload / CACHE_FILES['producer/launch_manifest.json'])
    gate = read(payload / CACHE_FILES['producer/PRODUCER_TECHNICAL_GATE.json'])
    output_freeze = read(payload / CACHE_FILES['OUTPUT_FREEZE.json'])
    assert origin['files']['engine2_complete.json'] == PRODUCER_COMPLETE_SHA256
    assert origin['files']['producer/launch_manifest.json'] == PRODUCER_MANIFEST_SHA256
    assert origin['files']['producer/engine2_producer.py'] == PRODUCER_SHA256
    assert origin['files']['producer/PRODUCER_TECHNICAL_GATE.json'] == PRODUCER_GATE_SHA256
    assert complete['status'] == 'COMPLETE_NEW_SINGLE_ORIGIN_ENGINE2'
    assert complete['execution_mode'] == 'NEW_SINGLE_ORIGIN_COMPUTATION'
    assert complete['computed_this_run'] and complete['single_origin'] and complete['public_ranker_refit_executed']
    for key in ('old_engine2_cache_used', 'cross_run_equality_tested', 'selection_by_outcome', 'experimental_training',
                'answer_ledger_loaded', 'query_to_identity_mapping_loaded', 'pubchem_executed', 'engine1_executed'):
        assert complete[key] is False
    assert complete['stopped_after_cell'] == 32 and complete['cpu_threads'] == 1
    assert complete['producer_sha256'] == PRODUCER_SHA256 and complete['payload_manifest_sha256'] == PRODUCER_MANIFEST_SHA256
    assert complete['queries'] == complete['n_queries'] == 40 and complete['spectra'] == 137
    assert output_freeze['files'] == complete['files'] and output_freeze['complete_sha256'] == PRODUCER_COMPLETE_SHA256
    for original, expected in complete['files'].items():
        assert origin['files'][original] == expected
    assert gate['status'] == 'PASS_PRODUCER_TECHNICAL_GATE' and gate['output_complete_sha256'] == PRODUCER_COMPLETE_SHA256
    assert gate['payload_manifest_sha256'] == PRODUCER_MANIFEST_SHA256 and gate['forbidden_exported_identities'] == 0
    assert gate['queries'] == 40 and gate['spectra'] == 137 and gate['exported_candidates'] == 1387
    # Consumer adapters must keep these computation/mask sources byte-identical.
    for name in ('public_0480.ipynb', 'queries.parquet', 'sample.csv', 'reference_mask.json',
                 'reference_identity_lookup.parquet', 'engine2_mask.py', 'component_mask.py', 'metric_key.py', 'legacy_mask.py'):
        assert sha(payload / name) == manifest['files'][name], 'Producer/consumer input or mask source drift: ' + name
    for key in ('query_sha256', 'sample_sha256', 'mask_sha256', 'lookup_sha256', 'source_sha256', 'frozen_sha256'):
        assert complete[key] == freeze[key]
    lists = read(payload / CACHE_FILES['eng_lists.json'])
    assert sha(payload / CACHE_FILES['eng_lists.json']) == freeze['shared_cache_sha256']
    canonical = json.dumps(lists, sort_keys=True, separators=(',', ':'), allow_nan=False)
    assert text_sha(canonical) == freeze['canonical_cache_sha256']
    assert len(freeze['ordered_query_ids']) == len(set(freeze['ordered_query_ids'])) == 40
    assert set(lists) == set(freeze['ordered_query_ids']) and len(lists) == 40, 'Frozen R69 has exactly 40 nonempty lists'
    for value in lists.values():
        assert set(value) == {'smiles', 'keys'}
        assert 1 <= len(value['smiles']) == len(value['keys']) <= 40
        assert len(value['keys']) == len(set(value['keys']))
        assert all(isinstance(s, str) and s for s in value['smiles'])
        assert all(isinstance(k, str) and len(k) == 14 for k in value['keys'])
    assert sum(len(value['smiles']) for value in lists.values()) == 1387
    mask = read(payload / CACHE_FILES['r68_engine2_mask.json'])
    assert mask['status'] == 'PASS_ENGINE2_RETRIEVAL_MASK' and mask['labels_loaded'] is False
    assert mask['mask_sha256'] == freeze['mask_sha256'] and mask['lookup_sha256'] == freeze['lookup_sha256']
    assert mask['library']['withdrawn_groups_found'] == 24 and mask['library']['remaining_forbidden'] == 0
    assert len(mask['record_checks']) == 40
    assert {row['query_id'] for row in mask['record_checks']} == set(lists)
    assert all(row['candidates'] > 0 and row['remaining_forbidden'] == 0 and row['neutral_mass_valid']
               and row['neural_logits_available'] and isinstance(row['target_mass'], (int, float))
               and 0 < row['target_mass'] < float('inf') for row in mask['record_checks'])
    assert mask['pool_reindexed'] is False and mask['pool_arrays_modified'] is False
    for name in ('windows', 'index_checks', 'channel_checks', 'submission_checks'):
        assert mask[name] and all(row['remaining_forbidden'] == 0 for row in mask[name])
    preflight = read(payload / CACHE_FILES['engine2_source_preflight.json'])
    cells = read(payload / CACHE_FILES['engine2_executed_cells.json'])
    assert cells == preflight['cells'] and [row['cell'] for row in cells] == [2, 5, 26, 28, 30, 32]
    computation = next(row for row in cells if row['cell'] == 32)
    assert computation['original_sha256'] == ORIGINAL_CELL32_SHA256 and computation['executed_sha256'] == COMPUTATION_CELL32_SHA256
    for name, expected in preflight['emitted_source_sha256'].items():
        assert origin['files']['eng/' + name] == expected
    assets = read(payload / CACHE_FILES['engine2_asset_bindings.json'])
    inputs = read(payload / CACHE_FILES['engine2_inputs.json'])
    assert assets['status'] == 'PASS_ENGINE2_INPUT_BINDINGS' and len(assets['assets']) == 15
    assert assets['assets'] == freeze['observed_assets'] and inputs['asset_bindings'] == assets
    assert assets['historical_full_roster_verified'] is False
    assert assets['historical_partial_pins'] == manifest['engine2_historical_partial_pins']
    assert len(assets['historical_partial_pins']) == 3
    for name, expected in assets['historical_partial_pins'].items():
        assert assets['assets'][name]['sha256'] == expected
    assert inputs['sample_id_order'] == freeze['ordered_query_ids']
    for key in ('query_sha256', 'sample_sha256', 'mask_sha256', 'lookup_sha256'):
        assert inputs[key] == freeze[key]
    loader = replacement_cell(original_cell(payload))
    return dict(freeze=freeze, origin=origin, lists=lists, mask=mask,
                loader_sha256=text_sha(loader), original_cell_sha256=ORIGINAL_CELL32_SHA256,
                computation_cell_sha256=COMPUTATION_CELL32_SHA256)


def resume_engine2(scope: dict[str, Any], *, payload: str | Path, root: str | Path) -> dict[str, Any]:
    """Populate ENG and preserve producer evidence with explicit reuse metadata."""
    import pandas as pd
    import pyarrow.parquet as pq
    from component_mask import RetrievalMask
    from engine2_mask import audit_engine2_coverage
    payload, root = Path(payload), Path(root)
    verified = validate_cache(payload)
    freeze, origin, lists = verified['freeze'], verified['origin'], verified['lists']
    arm = os.environ['R68_ARM']
    assert arm in ('baseline_observer', 'mass_delta_only')
    assert 'ENG' not in scope, 'Refuse existing Engine2 result'
    actual = [row for row in scope.get('_R68_EXECUTED_CELLS', []) if row['cell'] == 32]
    assert actual == [dict(cell=32, original_sha256=ORIGINAL_CELL32_SHA256, executed_sha256=verified['loader_sha256'])]
    manifest = read(payload / 'launch_manifest.json')
    assert str(manifest['experiment']).startswith('R69')
    assert manifest['n_queries'] == 40 and manifest['n_spectra'] == 137
    assert manifest['private'] is True and manifest['submission'] is False
    assert arm in manifest['arms']
    label_flags = [manifest[key] for key in ('labels_uploaded', 'labels_for_scoring_uploaded') if key in manifest]
    assert label_flags and all(value is False for value in label_flags)
    for name in list(CACHE_FILES.values()) + ['engine2_cache_freeze.json', 'engine2_resume.py']:
        assert manifest['files'][name] == sha(payload / name), 'Current manifest missing cached/loader binding: ' + name
    assert sha(Path(__file__)) == manifest['files']['engine2_resume.py'], 'Actual loader module differs from payload'
    comp = Path(scope['COMP'])
    assert sha(comp / 'test.parquet') == freeze['query_sha256']
    assert sha(comp / 'sample_submission.csv') == freeze['sample_sha256']
    query = pq.read_table(comp / 'test.parquet', columns=['molecule_id'], use_threads=False).to_pandas(use_threads=False)
    sample = pd.read_csv(comp / 'sample_submission.csv', dtype=str, keep_default_na=False)
    assert len(query) == 137 and len(sample) == 40 and sample.molecule_id.is_unique
    assert list(sample) == ['molecule_id', 'smiles'] and (sample.smiles == '').all()
    assert sample.molecule_id.tolist() == freeze['ordered_query_ids']
    assert set(query.molecule_id.astype(str)) == set(sample.molecule_id) == set(lists)
    coverage = audit_engine2_coverage(dict(te=query, ENG=lists), payload / CACHE_FILES['r68_engine2_mask.json'])
    assert coverage == freeze['coverage']
    identity_mask = RetrievalMask(payload)
    assert len(identity_mask.groups) == 24
    assert not any(identity_mask.forbidden(s, k) for value in lists.values() for s, k in zip(value['smiles'], value['keys']))
    for name in ('eng_lists.json', 'r68_engine2_mask.json', 'r68_engine2_reuse.json', 'engine2_reused'):
        assert not (root / name).exists(), 'Refuse stale reuse output: ' + name
    root.mkdir(parents=True, exist_ok=True)
    for original, flat in CACHE_FILES.items():
        target = root / 'engine2_reused' / original
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(payload / flat, target)
        assert sha(target) == origin['files'][original]
    shutil.copyfile(payload / 'engine2_cache_freeze.json', root / 'engine2_reused/engine2_cache_freeze.json')
    assert sha(root / 'engine2_reused/engine2_cache_freeze.json') == FREEZE_SHA256
    shutil.copyfile(payload / CACHE_FILES['eng_lists.json'], root / 'eng_lists.json')
    shutil.copyfile(payload / CACHE_FILES['r68_engine2_mask.json'], root / 'r68_engine2_mask.json')
    assert sha(root / 'eng_lists.json') == freeze['shared_cache_sha256']
    scope['ENG'] = lists
    receipt = dict(status='PASS_EXPLICIT_ENGINE2_REUSE', execution_mode='REUSED_SEALED_R69_SINGLE_ORIGIN',
        arm=arm, queries=40, spectra=137, coverage=coverage,
        computation_executed_this_run=False, loader_executed_this_run=True,
        actual_loader_sha256=verified['loader_sha256'], original_cell32_sha256=ORIGINAL_CELL32_SHA256,
        cached_computation_cell32_sha256=COMPUTATION_CELL32_SHA256,
        cache_freeze_sha256=FREEZE_SHA256, cache_sha256=freeze['shared_cache_sha256'],
        origin_notebook=origin['origin'], origin_version=1, producer_sha256=PRODUCER_SHA256,
        producer_complete_sha256=PRODUCER_COMPLETE_SHA256, producer_technical_gate_sha256=PRODUCER_GATE_SHA256,
        single_computation=True, cross_run_equality_tested=False, same_fixed_origin=True,
        producer_public_ranker_refit_executed=True, original_public_ranker_refit_executed_this_run=False,
        selection_by_outcome=False, current_payload_manifest_sha256=sha(payload / 'launch_manifest.json'),
        computation_payload_manifest_sha256=PRODUCER_MANIFEST_SHA256,
        query_sha256=freeze['query_sha256'], sample_sha256=freeze['sample_sha256'],
        mask_sha256=freeze['mask_sha256'], lookup_sha256=freeze['lookup_sha256'], source_sha256=SOURCE_SHA256,
        copied_original_receipt_sha256=sha(root / 'r68_engine2_mask.json'), metadata_and_order_preserved=True,
        remaining_forbidden=0, candidate_count=1387,
        original_engine2_key_metric_differences=origin['official_metric_differs_from_engine2_key'],
        original_metric_duplicates=origin['official_metric_duplicate_candidates'],
        copied_origin_artifact_count=len(CACHE_FILES), copied_cache_freeze_sha256=FREEZE_SHA256,
        historical_full_asset_roster_verified=False, research_only=True, submission_eligibility_claimed=False,
        upstream_training_generation_provenance_resolved=False,
        labels_loaded=False, query_to_identity_mapping_loaded=False, training=False, gpu_used=False)
    (root / 'r68_engine2_reuse.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return receipt


load_and_record = resume_engine2
