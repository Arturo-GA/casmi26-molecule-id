"""Allowlisted, private R69 Engine2 producer package; never reads the answer ledger."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
DATASET = 'jarturo/casmi26-r69-fresh-mass-inputs'
KERNEL = 'jarturo/casmi26-r69-fresh-engine2-producer'
SOURCE = 'dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    assert not (HERE / 'BUILD.json').exists() and not (HERE / 'upload').exists()
    assert shutil.disk_usage(ROOT).free >= 20 * 2**30
    panel = HERE / 'panel'
    safe = read(panel / 'safe_manifest.json')
    preparation = read(panel / 'PREPARATION_AUDIT.json')
    assert preparation['status'] == 'PASS_PREPARATION_AUDIT'
    assert safe['n_queries'] == 40 and safe['n_spectra'] == 137
    assert safe['withdrawn_count'] == 24 and safe['control_count'] == 16
    assert safe['selected_scaffold_groups'] == 40
    assert safe['r67_r68_metric_identity_overlap'] == safe['r67_r68_scaffold_overlap'] == 0
    assert safe['r61_r49_identity_group_overlap'] == 0
    assert not safe['selection_uses_previous_predictions']
    assert not safe['carboxyl_or_family_enrichment'] and not safe['other_reserves_read']
    assert sha(panel / 'queries.parquet') == safe['query_sha256']
    assert sha(panel / 'sample.csv') == safe['sample_sha256']
    assert sha(panel / 'PROTOCOL.txt') == safe['protocol_sha256']
    spec = safe['mask_payload']
    mask = (panel / spec['reference_mask_relative_path']).resolve()
    lookup = (panel / spec['lookup_relative_path']).resolve()
    assert mask.is_relative_to(panel.resolve()) and lookup.is_relative_to(panel.resolve())
    assert sha(mask) == spec['reference_mask_sha256'] and sha(lookup) == spec['lookup_sha256']
    assert not spec['query_to_identity_mapping_included'] and not spec['controls_intersect_forbidden_identity']
    prior = ROOT / 'experiments/r68_full_mass_repair/revisions/v3'
    source = prior / 'upload/public_0480.ipynb'
    assert sha(source) == SOURCE
    names = ['engine2_producer.py', 'producer_preflight.py', 'component_mask.py',
             'engine2_mask.py', 'metric_key.py', 'sitecustomize.py', 'legacy_mask.py', 'PROTOCOL.txt']
    files = {name: HERE / name for name in names}
    files.update({'public_0480.ipynb': source, 'queries.parquet': panel / 'queries.parquet',
                  'sample.csv': panel / 'sample.csv', 'safe_manifest.json': panel / 'safe_manifest.json',
                  'panel_protocol.txt': panel / 'PROTOCOL.txt', 'reference_mask.json': mask,
                  'reference_identity_lookup.parquet': lookup})
    for name, path in files.items():
        assert path.is_file(), name
        if path.suffix == '.py':
            compile(path.read_text(encoding='utf-8'), name, 'exec')
    upload = HERE / 'upload'
    upload.mkdir()
    for name, source_path in files.items():
        shutil.copyfile(source_path, upload / name)
    manifest = dict(utc=datetime.now(timezone.utc).isoformat(),
        experiment='R69_FRESH_MASS_CONFIRMATION', stage='ENGINE2_PRODUCER',
        n_queries=40, n_spectra=137, source_sha256=SOURCE,
        files={name: sha(upload / name) for name in files},
        panel_manifest_sha256=sha(panel / 'safe_manifest.json'),
        scientific_protocol_sha256=sha(HERE / 'PROTOCOL.txt'),
        labels_uploaded=False, query_truth_mapping_uploaded=False, private=True,
        experimental_training=False, original_public_ranker_refit_required=True,
        hard_timeout_seconds=12600, submission=False,
        engine2_historical_partial_pins={
            'train': '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98',
            'ranker/rank_train.npz': '41ccec87fba5f8ab255aaf5a723567f25bd766064265c5cc2b83ba2cf15f57f8',
            'ranker/sim_rank_rows_nofp.npz': 'c19ae76f69c7a3f23e67d2e27441830213eee941aa5658b47b1798872a61a7e9'},
        historical_full_engine2_asset_roster_verified=False)
    (upload / 'launch_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    metadata = read(prior / 'upload/dataset-metadata.json')
    metadata.update(id=DATASET, title='CASMI26 R69 Fresh Mass Inputs')
    (upload / 'dataset-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    from producer_preflight import check
    check(upload, HERE / 'producer_source_preflight_build.json')
    launch = HERE / 'launch'
    launch.mkdir()
    code = (HERE / 'kernel_template.py').read_text().replace('__MANIFEST_SHA256__', sha(upload / 'launch_manifest.json'))
    assert '__MANIFEST_SHA256__' not in code
    compile(code, 'kernel.py', 'exec')
    (launch / 'kernel.py').write_text(code, encoding='utf-8')
    meta = read(prior / 'launch/baseline_observer/kernel-metadata.json')
    meta.update(id=KERNEL, title='CASMI26 R69 Fresh Engine2 Producer')
    meta['dataset_sources'] = [DATASET if item == 'jarturo/casmi26-r68-full-mass-repair-inputs' else item
                               for item in meta['dataset_sources']]
    assert meta['is_private'] and meta['enable_gpu'] and not meta['enable_internet']
    (launch / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    report = dict(utc=datetime.now(timezone.utc).isoformat(), status='FROZEN_NOT_LAUNCHED',
        dataset=DATASET, kernel=KERNEL, manifest_sha256=sha(upload / 'launch_manifest.json'),
        kernel_sha256=sha(launch / 'kernel.py'), metadata_sha256=sha(launch / 'kernel-metadata.json'),
        builder_sha256=sha(Path(__file__)), payload_bytes=sum(p.stat().st_size for p in upload.iterdir()),
        panel_preparation_audit_sha256=sha(panel / 'PREPARATION_AUDIT.json'),
        n_queries=40, n_spectra=137, producer_hard_timeout_minutes=210,
        producer_eta_minutes=[120, 180], full_comparison_gpu_eta_hours=[5, 8],
        answers_read=False, answers_uploaded=False, submission=False)
    (HERE / 'BUILD.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
