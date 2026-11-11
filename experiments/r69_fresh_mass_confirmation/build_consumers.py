"""Freeze two R69 research consumers; this builder never launches or reads labels."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'consumers'
OLD = ROOT / 'experiments/r68_full_mass_repair/revisions/v3'
DATASET = 'jarturo/casmi26-r69-paired-consumer-inputs'
ARMS = {
    'baseline_observer': 'jarturo/casmi26-r69-full-control',
    'mass_delta_only': 'jarturo/casmi26-r69-full-mass-repair',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    sys.dont_write_bytecode = True
    assert not (OUT / 'BUILD.json').exists() and not (OUT / 'upload').exists()
    assert shutil.disk_usage(ROOT).free >= 20 * 2**30
    prior_build = read(OLD / 'BUILD.json')
    assert sha(OLD / 'upload/launch_manifest.json') == prior_build['manifest_sha256']
    prior = read(OLD / 'upload/launch_manifest.json')
    producer = read(HERE / 'upload/launch_manifest.json')
    safe = read(HERE / 'panel/safe_manifest.json')
    gate_path = HERE / 'checks/PRODUCER_TECHNICAL_GATE.json'
    assert sha(gate_path) == '0518f711b62161e2a2a6c329a8382a8250340834733c70c1930e6ae42411b907'
    gate = read(gate_path)
    assert gate['status'] == 'PASS_PRODUCER_TECHNICAL_GATE'
    assert gate['queries'] == 40 and gate['spectra'] == 137
    assert gate['queries_with_candidates'] == 40 and gate['forbidden_exported_identities'] == 0
    assert gate['payload_manifest_sha256'] == sha(HERE / 'upload/launch_manifest.json')
    assert gate['output_complete_sha256'] == sha(HERE / 'output_producer_v1/engine2_complete.json')
    assert safe['n_queries'] == 40 and safe['n_spectra'] == 137
    assert safe['withdrawn_count'] == 24 and safe['control_count'] == 16

    # Public predictive source, generation patch, models and parser policy remain byte-exact.
    old_names = ('public_adapter.py', 'public_0480.ipynb', 'final_model.pt',
                 'config_used.json', 'engine1_weight_pins.json', 'generation_patch.py',
                 'bootstrap.py', 'pubchem_mask.py', 'TECHNICAL_RECOVERY_V3.txt')
    files = {}
    for name in old_names:
        path = OLD / 'upload' / name
        assert sha(path) == prior['files'][name], name
        files[name] = path

    panel_names = ('component_mask.py', 'engine2_mask.py', 'metric_key.py',
                   'sitecustomize.py', 'legacy_mask.py', 'queries.parquet', 'sample.csv',
                   'safe_manifest.json', 'reference_mask.json',
                   'reference_identity_lookup.parquet', 'panel_protocol.txt', 'PROTOCOL.txt')
    for name in panel_names:
        path = HERE / 'upload' / name
        assert sha(path) == producer['files'][name], name
        files[name] = path
    for name in ('integration.py', 'full_audit.py', 'runner_patch.py',
                 'source_preflight.py', 'engine2_resume.py'):
        files[name] = OUT / name
    files['producer_technical_gate.json'] = gate_path

    sys.path.insert(0, str(OUT))
    from engine2_resume import CACHE_FILES, FREEZE_SHA256
    cache = OUT / 'cache'
    assert sha(cache / 'engine2_cache_freeze.json') == FREEZE_SHA256
    expected_cache = set(CACHE_FILES.values()) | {'engine2_cache_freeze.json'}
    assert {p.name for p in cache.iterdir()} == expected_cache, 'Unexpected cache contents'
    for name in sorted(expected_cache):
        assert name not in files
        files[name] = cache / name
    for name, path in files.items():
        assert path.is_file(), name
        if name.endswith('.py'):
            compile(path.read_text(encoding='utf-8'), name, 'exec')

    upload = OUT / 'upload'
    upload.mkdir()
    for name, path in files.items():
        shutil.copyfile(path, upload / name)
    manifest = dict(
        utc=datetime.now(timezone.utc).isoformat(), experiment='R69_FULL_MASS_CONFIRMATION',
        stage='PAIRED_FULL_CONSUMERS', n_queries=40, n_spectra=137,
        query_columns=safe['query_columns'], files={n: sha(upload / n) for n in sorted(files)},
        source_sha256=prior['source_sha256'], second_model_sha256=prior['second_model_sha256'],
        prior_full_sha256=prior['prior_full_sha256'], arms=list(ARMS),
        mask_sha256=sha(upload / 'reference_mask.json'),
        producer_manifest_sha256=gate['payload_manifest_sha256'],
        producer_complete_sha256=gate['output_complete_sha256'],
        producer_technical_gate_sha256=sha(gate_path), cache_freeze_sha256=FREEZE_SHA256,
        scientific_protocol_sha256=sha(upload / 'PROTOCOL.txt'),
        labels_for_scoring_uploaded=False, source_weights_unchanged=True,
        private=True, submission=False, research_only=True,
        upstream_generation_provenance_complete=False,
        hard_timeout_seconds=10800, actual_engine2_nonempty_queries=40,
        gpu_launch_requires_real40_pubchem_gate=True,
    )
    (upload / 'launch_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    metadata = read(OLD / 'upload/dataset-metadata.json')
    metadata.update(id=DATASET, title='CASMI26 R69 Paired Consumer Inputs')
    (upload / 'dataset-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    sys.path.insert(0, str(upload))
    from source_preflight import check
    check(upload, OUT / 'source_preflight_build.json')
    launches = {}
    template = (OUT / 'kernel_template.py').read_text(encoding='utf-8')
    for arm, ref in ARMS.items():
        folder = OUT / 'launch' / arm
        folder.mkdir(parents=True)
        code = template.replace('__MANIFEST_SHA256__', sha(upload / 'launch_manifest.json')).replace('__ARM__', arm)
        compile(code, 'kernel.py', 'exec')
        (folder / 'kernel.py').write_text(code, encoding='utf-8')
        meta = read(OLD / 'launch' / arm / 'kernel-metadata.json')
        meta.update(id=ref, title='CASMI26 R69 Full '+('Control' if arm == 'baseline_observer' else 'Mass Repair'))
        meta['dataset_sources'] = [DATASET if s == prior_build['dataset'] else s for s in meta['dataset_sources']]
        assert meta['is_private'] and meta['enable_gpu'] and not meta['enable_internet']
        (folder / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
        launches[arm] = dict(ref=ref, kernel_sha256=sha(folder / 'kernel.py'),
                            metadata_sha256=sha(folder / 'kernel-metadata.json'))
    result = dict(utc=datetime.now(timezone.utc).isoformat(),
                  status='FROZEN_AWAITING_REAL40_INPUT_GATE_AND_REVIEW', dataset=DATASET,
                  manifest_sha256=sha(upload / 'launch_manifest.json'), launches=launches,
                  builder_sha256=sha(Path(__file__)), payload_bytes=sum(p.stat().st_size for p in upload.iterdir()),
                  n_queries=40, n_spectra=137, single_origin_cache=True, research_only=True,
                  answers_read=False, labels_uploaded=False, submission=False, gpu_jobs_started=0,
                  eta_minutes_each=[90,150], hard_timeout_minutes_each=180)
    (OUT / 'BUILD.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
