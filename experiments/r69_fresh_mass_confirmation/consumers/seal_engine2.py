"""Seal R69's audited, single producer without labels or outcome selection."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, shutil

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
OUT = EXP / 'output_producer_v1'
PAYLOAD = EXP / 'upload'
COMPLETE_SHA = '5f16f7c372c957d1757a6653d8686d0d5d9e22ee054a998c131d1818191ef987'
MANIFEST_SHA = '05d8b54d7a0309401ec08b73400dbc47c9c43d2bdc934f54ce72ecc02245b72d'
GATE_SHA = '0518f711b62161e2a2a6c329a8382a8250340834733c70c1930e6ae42411b907'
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


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    cache = ROOT / 'cache'
    assert not cache.exists(), 'Refuse to overwrite the single-origin frozen cache'
    assert sha(OUT / 'engine2_complete.json') == COMPLETE_SHA
    assert sha(PAYLOAD / 'launch_manifest.json') == MANIFEST_SHA
    assert sha(EXP / 'checks/PRODUCER_TECHNICAL_GATE.json') == GATE_SHA
    complete, manifest = read(OUT / 'engine2_complete.json'), read(PAYLOAD / 'launch_manifest.json')
    gate = read(EXP / 'checks/PRODUCER_TECHNICAL_GATE.json')
    assert gate['status'] == 'PASS_PRODUCER_TECHNICAL_GATE'
    assert gate['output_complete_sha256'] == COMPLETE_SHA and gate['payload_manifest_sha256'] == MANIFEST_SHA
    assert gate['queries'] == 40 and gate['spectra'] == 137 and gate['exported_candidates'] == 1387
    assert complete['status'] == 'COMPLETE_NEW_SINGLE_ORIGIN_ENGINE2'
    assert complete['computed_this_run'] and complete['single_origin'] and not complete['old_engine2_cache_used']
    assert complete['answer_ledger_loaded'] is False and complete['query_to_identity_mapping_loaded'] is False
    assert complete['stopped_after_cell'] == 32 and not complete['engine1_executed'] and not complete['pubchem_executed']
    for name, expected in complete['files'].items():
        assert sha(OUT / name) == expected
    for name, expected in manifest['files'].items():
        assert sha(PAYLOAD / name) == expected
    launch = read(EXP / 'launch_receipt.json')
    assert launch['kernel'] == 'jarturo/casmi26-r69-fresh-engine2-producer' and launch['version'] == 1
    assert launch['kaggle_status'] == 'KernelWorkerStatus.COMPLETE'
    assert launch['complete_sha256'] == COMPLETE_SHA and launch['manifest_sha256'] == MANIFEST_SHA
    build = read(EXP / 'BUILD.json')
    assert build['kernel_sha256'] == launch['kernel_sha256']
    paths = {name: OUT / name for name in complete['files']}
    paths.update({
        'engine2_complete.json': OUT / 'engine2_complete.json',
        'OUTPUT_FREEZE.json': OUT / 'OUTPUT_FREEZE.json',
        'producer/launch_manifest.json': PAYLOAD / 'launch_manifest.json',
        'producer/engine2_producer.py': PAYLOAD / 'engine2_producer.py',
        'producer/producer_preflight.py': PAYLOAD / 'producer_preflight.py',
        'producer/launch_receipt.json': EXP / 'launch_receipt.json',
        'producer/BUILD.json': EXP / 'BUILD.json',
        'producer/PRODUCER_TECHNICAL_GATE.json': EXP / 'checks/PRODUCER_TECHNICAL_GATE.json',
    })
    assert set(paths) == set(CACHE_FILES)
    lists = read(OUT / 'eng_lists.json')
    inputs = read(OUT / 'engine2_inputs.json')
    cells = read(OUT / 'engine2_executed_cells.json')
    cell32 = next(row for row in cells if row['cell'] == 32)
    assert len(lists) == len(inputs['sample_id_order']) == 40
    assert set(lists) == set(inputs['sample_id_order'])
    assert sum(len(row['smiles']) for row in lists.values()) == 1387
    canonical = json.dumps(lists, sort_keys=True, separators=(',', ':'), allow_nan=False)
    origin = dict(origin=launch['kernel'], version=1, kernel_sha256=build['kernel_sha256'],
        complete_sha256=COMPLETE_SHA, producer_sha256=complete['producer_sha256'],
        manifest_sha256=MANIFEST_SHA, source_cell32_sha256=cell32['executed_sha256'],
        files={name: sha(path) for name, path in paths.items()}, candidates_in_export=1387,
        official_metric_differs_from_engine2_key=gate['original_key_differs_from_metric_count'],
        official_metric_duplicate_candidates=gate['within_query_metric_duplicate_positions'],
        public_ranker_refit_executed=True, engine1_not_started=True, pubchem_not_started=True)
    report = dict(utc=datetime.now(timezone.utc).isoformat(), status='PASS_SINGLE_ORIGIN_ENGINE2_CACHE_FREEZE',
        experiment='R69', origin=origin, origin_count=1, single_computation=True,
        cross_run_equality_tested=False, selection_by_outcome=False, computed_queries=40, spectra=137,
        candidates_in_export=1387, ordered_query_ids=inputs['sample_id_order'], coverage=complete['coverage'],
        source_sha256=complete['source_sha256'], frozen_sha256=complete['frozen_sha256'],
        query_sha256=complete['query_sha256'], sample_sha256=complete['sample_sha256'],
        mask_sha256=complete['mask_sha256'], lookup_sha256=complete['lookup_sha256'],
        payload_manifest_sha256=MANIFEST_SHA, producer_complete_sha256=COMPLETE_SHA,
        producer_technical_gate_sha256=GATE_SHA, shared_cache_sha256=complete['files']['eng_lists.json'],
        canonical_cache_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
        cache_files=CACHE_FILES, observed_assets=read(OUT / 'engine2_asset_bindings.json')['assets'],
        historical_full_roster_verified=False, answers_loaded=False, query_truth_mapping_loaded=False,
        research_only=True, submission_eligibility_claimed=False,
        upstream_training_generation_provenance_resolved=False, seal_script_sha256=sha(Path(__file__)))
    cache.mkdir()
    for name, target in CACHE_FILES.items():
        shutil.copyfile(paths[name], cache / target)
        assert sha(cache / target) == origin['files'][name]
    (cache / 'engine2_cache_freeze.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(status=report['status'], files=len(CACHE_FILES), queries=40, spectra=137,
                         candidates=1387, freeze_sha256=sha(cache / 'engine2_cache_freeze.json'))))


if __name__ == '__main__':
    main()
