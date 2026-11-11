"""Build query-only R66 full-.480 external baseline; never launch or evaluate answers."""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = HERE.parent / 'r61_full_base_bridge96'
PANEL = ROOT / 'research/r66_blind_elimination/external_panel'
SOURCE_SHA = 'dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
SECOND_SHA = 'c08d2101154d057890de088be63834eb622468892a3b842512fdc5a65e02ff46'
EXPERIMENT = 'R66-FULL-0480-RARE-EXTERNAL'
DATASET = 'jarturo/casmi26-r66-rare-external-inputs'
KERNEL = 'jarturo/casmi26-r66-rare-external-0480'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def replace_once(text, old, new):
    assert text.count(old) == 1, 'Expected exactly one source anchor: ' + old[:100]
    return text.replace(old, new)


def main():
    assert not (HERE / 'BUILD.json').exists(), 'Do not rebuild a frozen package'
    assert not (HERE / 'upload').exists() and not (HERE / 'launch').exists()
    assert shutil.disk_usage(ROOT).free > 20 * (1 << 30)
    query_path = PANEL / 'queries.parquet'
    sample_path = PANEL / 'sample.csv'
    safe_path = PANEL / 'safe_manifest.json'
    safe = read(safe_path)
    queries = pq.read_table(query_path, use_threads=False).to_pandas(use_threads=False)
    sample = pd.read_csv(sample_path, dtype=str, keep_default_na=False)
    prior = read(PREV / 'upload/launch_manifest.json')
    nq, ns = len(sample), len(queries)
    assert 1 <= nq <= 96 and sample.molecule_id.is_unique
    assert list(sample.columns) == ['molecule_id', 'smiles'] and sample.smiles.eq('').all()
    assert set(queries.molecule_id) == set(sample.molecule_id)
    assert list(queries.columns) == prior['query_columns']
    assert not {'smiles', 'formula', 'molecular_formula', 'key', 'identity_group',
                'precursor_error_ppm', 'difficulty', 'rare'} & set(queries.columns)
    assert pq.read_schema(query_path).equals(pq.read_schema(PREV / 'upload/queries.parquet'), check_metadata=False)
    for row in queries.itertuples(index=False):
        mz = np.asarray(row.ms2_mzs, dtype=np.float64)
        intensity = np.asarray(row.ms2_normalized_intensities, dtype=np.float64)
        assert mz.ndim == intensity.ndim == 1 and len(mz) == len(intensity) > 0
        assert np.isfinite(mz).all() and np.isfinite(intensity).all()
        assert (mz > 0).all() and (intensity >= 0).all()
        assert np.isfinite(row.precursor_mz) and row.precursor_mz > 0
    # This safe manifest is supplied by the separate curator. Never load its private ledger.
    for key, expected in [('n_queries', nq), ('n_spectra', ns)]:
        if key in safe:
            assert safe[key] == expected, key
    assert safe['query_sha256'] == sha(query_path)
    assert safe['sample_sha256'] == sha(sample_path)
    assert safe['status'] == 'FROZEN_BEFORE_NEW_BASELINE_PREDICTIONS'
    assert safe['artifact_version'] == 2
    for key in ('train_identity_overlap', 'msg_identity_overlap', 'neural_manifest_identity_overlap'):
        assert safe[key] == 0, key
    assert safe['reference_alias_overlap'] == 0
    assert safe['sealed_reserves_opened'] is False and safe['NIST_used'] is False
    assert safe['selection']['old_predictions_used'] is False
    assert not {'roster', 'labels', 'answers', 'cases', 'query_groups', 'selected_ids'} & set(safe)
    copied = ['public_0480.ipynb', 'final_model.pt', 'config_used.json', 'metric_key.py', 'sitecustomize.py']
    for name in copied + ['public_adapter.py']:
        assert sha(PREV / 'upload' / name) == prior['files'][name], name
    assert sha(PREV / 'upload/public_0480.ipynb') == SOURCE_SHA
    assert sha(PREV / 'upload/final_model.pt') == SECOND_SHA

    adapter = (PREV / 'upload/public_adapter.py').read_text(encoding='utf-8')
    adapter = replace_once(adapter,
        '"""Complete pinned0.480; benchmark paths, reference masking and diagnostic exports."""',
        '"""Complete pinned0.480; external query paths and diagnostic exports, no reference mask."""')
    adapter = replace_once(adapter,
        "        if i==32:\n            from mask_references import patch_engine_cell\n            code=patch_engine_cell(code)\n", '')
    adapter = replace_once(adapter,
        "        if i==36:\n            from mask_references import mask_main_caches\n            mask_main_caches(scope)\n", '')
    adapter = replace_once(adapter, "'Masked reference stage failed'", "'Original external reference stage failed'")
    adapter = replace_once(adapter,
        "source_adaptations=['R61 query paths','R61 identity-group references excluded; catalogues preserved','diagnostic candidate export','CPU thread limit1']",
        "source_adaptations=['R66 external query paths','original reference libraries unchanged','diagnostic candidate export','CPU thread limit1']")
    adapter = adapter.replace('r61_baseline_0480_masked.csv', 'r66_baseline_0480_external.csv')
    old = """    reference={name:json.loads((root/('r61_reference_'+name+'.json')).read_text()) for name in ('main','engine2')}
    assert all(v['status']=='PASS' and v['identities_removed']==312 and v['remaining_forbidden']==0 for v in reference.values())"""
    new = """    reference=dict(reference_mask_applied=False,original_reference_libraries_unchanged=True,
        curated_exclusion_report_file='safe_manifest.json',
        curated_exclusion_report_sha256=sha(payload/'safe_manifest.json'),
        exclusion_report_is_precomputed_not_runtime_mask=True)"""
    adapter = replace_once(adapter, old, new)
    adapter = replace_once(adapter,
        '        reference_exclusion=reference,simulator_coverage=rejects,physical=physical,merge=merge,',
        '        reference_mask_applied=False,reference_exclusion=reference,simulator_coverage=rejects,physical=physical,merge=merge,')
    adapter = replace_once(adapter,
        '        outcome_metrics_computed=False,public_final_weights_exposed=True,sealed_reserves_opened=False,',
        "        outcome_metrics_computed=False,public_final_weights_used=True,\n        exposure_scope='See curator safe manifest; no universal unseen-weight claim',sealed_reserves_opened=False,")
    assert 'mask_references' not in adapter and 'identities_removed' not in adapter
    assert "if i==37:" in adapter and "scope['R61_PUBLIC_PIN_CHECKED']" in adapter
    assert "assert len(final)==pins['n_queries']" in adapter
    compile(adapter, 'public_adapter.py', 'exec')

    # All source mutations validated before creating the output package.
    up = HERE / 'upload'
    launch = HERE / 'launch'
    up.mkdir()
    launch.mkdir()
    for name in copied:
        shutil.copyfile(PREV / 'upload' / name, up / name)
    shutil.copyfile(query_path, up / 'queries.parquet')
    shutil.copyfile(sample_path, up / 'sample.csv')
    shutil.copyfile(safe_path, up / 'safe_manifest.json')
    (up / 'public_adapter.py').write_text(adapter, encoding='utf-8')
    manifest = dict(
        utc=datetime.now(timezone.utc).isoformat(), experiment=EXPERIMENT, artifact_version=2,
        n_queries=nq, n_spectra=ns, query_columns=list(queries.columns),
        files={p.name: sha(p) for p in sorted(up.iterdir())},
        source_sha256=SOURCE_SHA, second_model_sha256=SECOND_SHA,
        second_config_used_sha256=sha(up / 'config_used.json'),
        prior_full_sha256=prior['prior_full_sha256'], public_bundle_fail_fast=True,
        labels_for_scoring_uploaded=False, reference_mask_applied=False,
        original_reference_libraries_unchanged=True, curator_safe_manifest_sha256=sha(safe_path),
        development_queries_previously_observed=True, private=True, competition_submission=False,
        legacy_output_prefix='r61 retained for unchanged audit/consumer compatibility',
        baseline_output='r66_baseline_0480_external.csv', hard_timeout_seconds=12000,
    )
    (up / 'launch_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    dmeta = read(PREV / 'upload/dataset-metadata.json')
    dmeta.update(id=DATASET, title='CASMI26 R66 Rare External Inputs')
    (up / 'dataset-metadata.json').write_text(json.dumps(dmeta, indent=2) + '\n', encoding='utf-8')

    kernel = (PREV / 'launch/kernel.py').read_text(encoding='utf-8')
    kernel = replace_once(kernel, sha(PREV / 'upload/launch_manifest.json'), sha(up / 'launch_manifest.json'))
    kernel = replace_once(kernel, "'R61-FULL-0480-MASKED-BRIDGE96'", repr(EXPERIMENT))
    kernel = replace_once(kernel, 'reference_exclusion_only=True', 'reference_mask_applied=False')
    kernel = replace_once(kernel, "'r61_reference_main.json','r61_reference_engine2.json',", '')
    kernel = kernel.replace('r61_baseline_0480_masked.csv', 'r66_baseline_0480_external.csv')
    kernel = replace_once(kernel,
        '"""Private full-base R61 technical fixture. No training, labels or submission API."""',
        '"""Private R66 external full-.480 baseline. No training, labels or submission API."""')
    assert 'elapsed>=12000' in kernel and 'mask_references' not in kernel
    compile(kernel, 'kernel.py', 'exec')
    (launch / 'kernel.py').write_text(kernel, encoding='utf-8')
    metadata = read(PREV / 'launch/kernel-metadata.json')
    metadata.update(id=KERNEL, title='CASMI26 R66 Rare External 0480')
    metadata['dataset_sources'] = [DATASET if d == 'jarturo/casmi26-r61-bridge96-inputs' else d
                                   for d in metadata['dataset_sources']]
    assert metadata['is_private'] and not metadata['enable_internet'] and not metadata['kernel_sources']
    (launch / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    for p in list(up.glob('*.py')) + [launch / 'kernel.py']:
        compile(p.read_text(encoding='utf-8'), str(p), 'exec')
    assert set(manifest['files']) == set(copied + ['queries.parquet', 'sample.csv', 'safe_manifest.json', 'public_adapter.py'])
    assert sha(up / 'public_0480.ipynb') == SOURCE_SHA and sha(up / 'final_model.pt') == SECOND_SHA
    build = dict(
        utc=datetime.now(timezone.utc).isoformat(), status='PREPARED_NOT_LAUNCHED', experiment=EXPERIMENT, artifact_version=2,
        n_queries=nq, n_spectra=ns, query_sha256=sha(query_path), sample_sha256=sha(sample_path),
        curator_safe_manifest_sha256=sha(safe_path), builder_sha256=sha(Path(__file__)),
        source_and_weights_unchanged=True, reference_mask_applied=False,
        labels_uploaded=False, targets_read=False, sealed_reserves_opened=False,
        manifest_sha256=sha(up / 'launch_manifest.json'), kernel_sha256=sha(launch / 'kernel.py'),
        metadata_sha256=sha(launch / 'kernel-metadata.json'),
        payload_bytes=sum(p.stat().st_size for p in up.iterdir()), hard_timeout_seconds=12000,
        private=True, submission=False, trained=False, launched=False,
    )
    (HERE / 'BUILD.json').write_text(json.dumps(build, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(build, indent=2))


if __name__ == '__main__':
    main()
