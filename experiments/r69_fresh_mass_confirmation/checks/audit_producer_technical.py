"""R69 technical audit only: no answer table, groups-by-query or metrics."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
from datetime import datetime, timezone
import ast, hashlib, json, sys
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1); pa.set_io_thread_count(1)
EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OUT = EXP / 'output_producer_v1'
PAYLOAD = EXP / 'upload'
CHECKS = EXP / 'checks'
EXPECTED_COMPLETE = '5f16f7c372c957d1757a6653d8686d0d5d9e22ee054a998c131d1818191ef987'
EXPECTED_MANIFEST = '05d8b54d7a0309401ec08b73400dbc47c9c43d2bdc934f54ce72ecc02245b72d'
EXPECTED_PANEL_FREEZE = '589b1f3af7c16cf6b1b2fc3de1b7ea63c70e49573c8254af3f8c3fe63418fd30'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


assert not (CHECKS / 'PRODUCER_TECHNICAL_GATE.json').exists(), 'Do not overwrite a technical gate'
before = {p.relative_to(OUT).as_posix(): sha(p) for p in OUT.rglob('*') if p.is_file()}
assert sha(OUT / 'engine2_complete.json') == EXPECTED_COMPLETE
assert sha(PAYLOAD / 'launch_manifest.json') == EXPECTED_MANIFEST
complete = read(OUT / 'engine2_complete.json')
freeze = read(OUT / 'OUTPUT_FREEZE.json')
manifest = read(PAYLOAD / 'launch_manifest.json')
assert freeze['complete_sha256'] == EXPECTED_COMPLETE
assert freeze['manifest_sha256'] == EXPECTED_MANIFEST
assert freeze['origin'] == 'jarturo/casmi26-r69-fresh-engine2-producer' and freeze['version'] == 1
assert freeze['files'] == complete['files'] and len(complete['files']) == 12
for name, expected in complete['files'].items():
    assert '..' not in Path(name).parts and not Path(name).is_absolute()
    assert sha(OUT / name) == expected
for name, expected in manifest['files'].items():
    assert Path(name).name == name and sha(PAYLOAD / name) == expected
assert complete['payload_manifest_sha256'] == EXPECTED_MANIFEST
assert complete['producer_sha256'] == manifest['files']['engine2_producer.py']
assert complete['status'] == 'COMPLETE_NEW_SINGLE_ORIGIN_ENGINE2'
assert complete['execution_mode'] == 'NEW_SINGLE_ORIGIN_COMPUTATION'
assert complete['computed_this_run'] and complete['single_origin'] and complete['public_ranker_refit_executed']
for field in ('old_engine2_cache_used', 'cross_run_equality_tested', 'selection_by_outcome', 'experimental_training',
              'answer_ledger_loaded', 'query_to_identity_mapping_loaded', 'pubchem_executed', 'engine1_executed'):
    assert complete[field] is False, field
assert complete['public_training_data_loaded'] is True
assert complete['queries'] == complete['n_queries'] == 40 and complete['spectra'] == 137
assert complete['stopped_after_cell'] == 32 and complete['cpu_threads'] == 1
assert manifest['labels_uploaded'] is False and manifest['query_truth_mapping_uploaded'] is False
assert manifest['submission'] is False and manifest['private'] is True
assert not any(word in name.lower() for name in manifest['files'] for word in ('answers', 'curator_private', 'engine2_cache'))
panel = EXP / 'panel'
assert sha(panel / 'PANEL_FREEZE.json') == EXPECTED_PANEL_FREEZE
panel_freeze = read(panel / 'PANEL_FREEZE.json')
safe = read(PAYLOAD / 'safe_manifest.json')
assert sha(PAYLOAD / 'safe_manifest.json') == panel_freeze['safe_manifest_sha256']
assert sha(panel / 'PREPARATION_AUDIT.json') == panel_freeze['preparation_audit_sha256']
assert read(panel / 'PREPARATION_AUDIT.json')['status'] == 'PASS_PREPARATION_AUDIT'
for field, name in [('query_sha256', 'queries.parquet'), ('sample_sha256', 'sample.csv'),
                    ('mask_sha256', 'reference_mask.json'), ('lookup_sha256', 'reference_identity_lookup.parquet')]:
    assert complete[field] == manifest['files'][name] == sha(PAYLOAD / name)
assert safe['query_sha256'] == complete['query_sha256']
assert safe['sample_sha256'] == complete['sample_sha256']
assert safe['mask_payload']['reference_mask_sha256'] == complete['mask_sha256']
assert safe['mask_payload']['lookup_sha256'] == complete['lookup_sha256']
sys.path.insert(0, str(PAYLOAD))
from producer_preflight import check, extract, prepare_cells, emitted_sources, neutral_mass_helper
from engine2_mask import audit_engine2_coverage, FUNCTION_PINS, _canonical_ast
from component_mask import RetrievalMask
from metric_key import metric_key
local_preflight = check(PAYLOAD)
executed = read(OUT / 'engine2_executed_cells.json')
actual_preflight = read(OUT / 'engine2_source_preflight.json')
assert executed == actual_preflight['cells'] == local_preflight['cells']
assert actual_preflight['python'] == '3.13.16'
for name in ('status', 'source_sha256', 'frozen_sha256', 'execution_mode', 'emitted_source_sha256', 'selected_cells'):
    assert actual_preflight[name] == local_preflight[name]
assert complete['source_sha256'] == local_preflight['source_sha256']
assert complete['frozen_sha256'] == local_preflight['frozen_sha256']
cells = prepare_cells(extract(PAYLOAD))
emitted = emitted_sources(cells[32]['code'])
for name, source in emitted.items():
    assert sha(OUT / 'eng' / name) == digest(source) == actual_preflight['emitted_source_sha256'][name]
body = ast.parse(emitted['casmi_engine.py'])
functions = {node.name: node for node in body.body if isinstance(node, ast.FunctionDef)}
for name, expected in FUNCTION_PINS.items():
    assert digest(_canonical_ast(functions[name])) == expected
assert "workers=1, w_pv=0.88" in emitted['eng_runner.py']
assert "np.argsort(-bl[mid], kind='mergesort')[:80]" in emitted['eng_runner.py']
assert "if len(smis) >= 40:" in emitted['eng_runner.py']
assert "smis.append(s); keys.append(k)" in emitted['eng_runner.py']
public_key_scope = {'_g': {}}
module = ast.Module(body=[functions['canon_key']], type_ignores=[])
exec(compile(module, 'public_engine2_canonical_key_only', 'exec'), public_key_scope)
public_key = public_key_scope['canon_key']
bindings = read(OUT / 'engine2_asset_bindings.json')
assets = bindings['assets']
expected_asset_names = {'train', 'coconut/coco_fp.npy', 'coconut/coco_mass.npy', 'coconut/coco_meta.pkl', 'coconut/fp_bits.npy',
    'bio/bio_fp.npy', 'bio/bio_mass.npy', 'bio/bio_meta.pkl', 'pubchemlite/pubchemlite_fp.npy', 'pubchemlite/pubchemlite_mass.npy',
    'pubchemlite/pubchemlite_meta.pkl', 'ranker/rank_train.npz', 'ranker/sim_rank_rows_nofp.npz', 'fp/fp_merged_m1.pt', 'fp/fp_single_s2.pt'}
assert set(assets) == expected_asset_names and len(assets) == 15
assert bindings['status'] == 'PASS_ENGINE2_INPUT_BINDINGS'
assert bindings['historical_hashes_verified'] is False and bindings['historical_full_roster_verified'] is False
assert bindings['historical_partial_pins'] == manifest['engine2_historical_partial_pins']
assert set(bindings['historical_partial_verified_keys']) == {'train', 'ranker/rank_train.npz', 'ranker/sim_rank_rows_nofp.npz'}
for name, expected in bindings['historical_partial_pins'].items():
    assert assets[name]['sha256'] == expected
historical = read(EXP / 'base_engine1_historical_pins.json')
assert historical['files']['enveda-CASMI26-molecule-id-mass-spectra/train.parquet'] == assets['train']['sha256']
assert historical['files']['casmi26-ranker-features/rank_train.npz'] == assets['ranker/rank_train.npz']['sha256']
assert historical['files']['casmi26-simulated-ranker-rows/sim_rank_rows_nofp.npz'] == assets['ranker/sim_rank_rows_nofp.npz']['sha256']
inventory_path = EXP / 'r68_reference_asset_inventory.json'
historical_dir = ROOT / 'experiments/r68_full_mass_repair/output_v3/baseline_observer'
assert sha(historical_dir / 'r68_complete.json') == historical['reference_complete_sha256']
historical_complete = read(historical_dir / 'r68_complete.json')
assert sha(historical_dir / 'v43_execution_receipt.json') == historical_complete['files']['v43_execution_receipt.json']
historical_receipt = read(historical_dir / 'v43_execution_receipt.json')
original_inventory_path = historical_dir / 'v43_mounted_input_hashes.json'
assert sha(original_inventory_path) == historical_receipt['mounted_input_inventory']['sha256'] == historical['reference_inventory_sha256']
original_inventory = {entry['path']: entry for entry in read(original_inventory_path)}
inventory = {entry['path']: entry for entry in read(inventory_path)}
assert all(original_inventory.get(path) == entry for path, entry in inventory.items()), 'Filtered inventory changed an original record'
historical_full_matches = []
historical_head_tail_only = []
for name, entry in assets.items():
    assert entry['bytes'] > 0 and len(entry['sha256']) == 64
    if entry['path'] in inventory:
        prior = inventory[entry['path']]
        assert prior['bytes'] == entry['bytes']
        if prior.get('full'):
            assert prior['sha256'] == entry['sha256']
            historical_full_matches.append(name)
        else:
            historical_head_tail_only.append(name)
assert bindings['fp_models'] == 2
assert set(bindings['fp_model_paths']) == {assets['fp/fp_merged_m1.pt']['path'], assets['fp/fp_single_s2.pt']['path']}
inputs = read(OUT / 'engine2_inputs.json')
assert inputs['asset_bindings'] == bindings
for field in ('query_sha256', 'sample_sha256', 'mask_sha256', 'lookup_sha256', 'queries', 'spectra'):
    assert inputs[field] == complete[field]
sample = pd.read_csv(PAYLOAD / 'sample.csv', keep_default_na=False)
assert list(sample.columns) == ['molecule_id', 'smiles'] and sample.molecule_id.is_unique and (sample.smiles == '').all()
assert sample.molecule_id.tolist() == inputs['sample_id_order']
queries = pd.read_parquet(PAYLOAD / 'queries.parquet')
assert set(queries.molecule_id) == set(sample.molecule_id) and len(queries) == 137
assert queries.molecule_id.nunique() == 40
neutral = neutral_mass_helper(PAYLOAD)
mass_by_query = {mid: float(np.median(neutral(rows.precursor_mz.values.astype(np.float64), rows.adduct.astype(str).values)))
                 for mid, rows in queries.groupby('molecule_id')}
input_audit = read(OUT / 'engine2_query_input_audit.json')
assert input_audit['status'] == 'PASS_QUERY_SCHEMA_AND_PUBLIC_NEUTRAL_MASS'
assert input_audit['queries'] == 40 and input_audit['spectra'] == 137 and input_audit['answer_ledger_loaded'] is False
assert len(input_audit['records']) == 40 and {r['query_id'] for r in input_audit['records']} == set(sample.molecule_id)
for row in input_audit['records']:
    assert np.isclose(row['target_mass'], mass_by_query[row['query_id']], rtol=0, atol=1e-9)
    assert row['valid_adduct_records'] == row['spectra'] == int((queries.molecule_id == row['query_id']).sum())
eng = read(OUT / 'eng_lists.json')
receipt = read(OUT / 'r68_engine2_mask.json')
coverage = audit_engine2_coverage({'te': queries, 'ENG': eng}, OUT / 'r68_engine2_mask.json')
assert coverage == complete['coverage']
assert receipt['status'] == 'PASS_ENGINE2_RETRIEVAL_MASK' and receipt['scope'] == 'ENGINE2_LIBRARY_POOL_AND_ANALOGS'
assert receipt['mask_sha256'] == complete['mask_sha256'] and receipt['lookup_sha256'] == complete['lookup_sha256']
assert receipt['labels_loaded'] is False and receipt['source_function_pins'] == FUNCTION_PINS
assert receipt['pool_reindexed'] is False and receipt['pool_arrays_modified'] is False
mask = RetrievalMask(PAYLOAD)
assert len(mask.groups) == 24
lib = receipt['library']
assert lib['withdrawn_groups_found'] == 24 and lib['remaining_forbidden'] == 0 and lib['original_pool_indices_preserved'] is True
assert lib['rows_before'] - lib['removed'] == lib['rows_after'] and lib['removed'] > 0
for channel in ('windows', 'index_checks', 'channel_checks', 'record_checks', 'submission_checks'):
    assert receipt[channel], channel
    assert all(row['remaining_forbidden'] == 0 for row in receipt[channel])
for row in receipt['windows']:
    assert row['before'] - row['removed'] == row['after'] and row['removed'] >= 0
assert len(receipt['record_checks']) == len(receipt['channel_checks']) == 40
assert all(row['queries'] == 40 for row in receipt['submission_checks'])
records = {row['query_id']: row for row in receipt['record_checks']}
assert set(records) == set(eng) == set(sample.molecule_id)
for mid, row in records.items():
    assert row['neutral_mass_valid'] and row['neural_logits_available']
    assert np.isclose(row['target_mass'], mass_by_query[mid], rtol=0, atol=1e-9)
count = 0
metric_differences = 0
metric_duplicate_positions = 0
for mid, row in eng.items():
    assert set(row) == {'smiles', 'keys'}
    assert 1 <= len(row['smiles']) == len(row['keys']) <= 40
    assert len(set(row['keys'])) == len(row['keys'])
    assert len(row['smiles']) <= records[mid]['candidates']
    metric_keys = []
    for smiles, key in zip(row['smiles'], row['keys']):
        assert isinstance(smiles, str) and smiles and isinstance(key, str) and len(key) == 14
        assert public_key(smiles) == key, 'Export violates exact original canonical-key contract'
        canonical = metric_key(smiles)
        assert canonical, 'Unreadable metric candidate'
        assert not mask.forbidden(smiles, key)
        assert canonical not in mask.keys and canonical not in mask.raw
        metric_differences += int(canonical != key)
        metric_keys.append(canonical)
        count += 1
    metric_duplicate_positions += len(metric_keys) - len(set(metric_keys))
assert count == complete['exported_candidates'] == 1387
log = (OUT / 'engine2_child.log').read_text(encoding='utf-8')
assert 'engine lists 40 ' in log and '+ PubChemLite CC0 ' in log
assert 'PubChemLite CC0 skipped:' not in log and 'Traceback' not in log
assert '4 GBMs on ' in log and '8 GBMs on ' in log and '1 single + 1 merged on cuda' in log
after = {p.relative_to(OUT).as_posix(): sha(p) for p in OUT.rglob('*') if p.is_file()}
assert before == after, 'Output bytes changed during audit'
report = dict(
    utc=datetime.now(timezone.utc).isoformat(), status='PASS_PRODUCER_TECHNICAL_GATE',
    experiment='R69', stage='NEW_SINGLE_ORIGIN_ENGINE2_ONLY', output_complete_sha256=EXPECTED_COMPLETE,
    payload_manifest_sha256=EXPECTED_MANIFEST, panel_freeze_sha256=EXPECTED_PANEL_FREEZE,
    audit_script_sha256=sha(Path(__file__)), frozen_output_files_verified=12,
    queries=40, spectra=137, queries_with_candidates=40, audited_empty_queries=0,
    exported_candidates=count, original_canonical_key_contract_matches=count,
    original_key_differs_from_metric_count=metric_differences, within_query_metric_duplicate_positions=metric_duplicate_positions,
    candidates_modified=False, original_array_pairing_verified=True,
    serialized_candidate_order_preserved_by_hash=True, source_ordering_contract_verified=True,
    numerical_ranking_recomputed=False, emitted_sources_verified=4, executed_cells_verified=[2,5,26,28,30,32],
    public_function_ast_pins_verified=5, observed_runtime_assets_bound=15, mandatory_historical_full_pins_verified=3,
    filtered_inventory_is_exact_subset_of_committed_original=True,
    filtered_inventory_entries=len(inventory), original_inventory_entries=len(original_inventory),
    additional_inventory_full_hash_matches=sorted(set(historical_full_matches) - set(bindings['historical_partial_pins'])),
    inventory_head_tail_only_not_full_verified=sorted(historical_head_tail_only), historical_full_asset_roster_verified=False,
    withdrawn_identity_groups_found=24, library=lib, pool_rows=receipt['pool_rows'],
    mass_windows=len(receipt['windows']), channel_checks=len(receipt['channel_checks']),
    record_checks=len(receipt['record_checks']), submission_variants=len(receipt['submission_checks']),
    forbidden_exported_identities=0, pool_reindexed=False,
    original_public_ranker_refit_executed=True, new_experimental_training=False,
    single_origin=True, old_cache_reused=False, cross_run_equality_claimed=False,
    answer_ledger_opened=False, query_to_truth_join_performed=False, scientific_metrics_computed=False,
    control_membership_opened=False, other_reserves_read=False, GPU=False, network=False,
    next_stage_technical_permission='May seal this producer output for paired consumers; consumer scientific provenance/gates remain separate.',
    limitations=[
        'Technical gate only. No outcomes, MRR, coverage of true molecules or arm comparison measured.',
        'Fifteen runtime assets have observed full hashes; only three mandatory historical full hashes were pre-pinned.',
        'Scores/intermediate ranked arrays were not exported; numerical ranking was not re-executed. Exact original export source and serialized order were verified.',
        'Public train/ranker exposure remains; this is not evidence of unseen-weight class3 generalization.',
        'Pending broader scientific provenance review is outside this technical gate and is not resolved by PASS.',
    ])
(CHECKS / 'PRODUCER_TECHNICAL_GATE.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2))
