"""Build the private, label-free R70 CPU census payload; never publish or run it."""
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R69 = ROOT / 'experiments/r69_fresh_mass_confirmation'
SOURCE = R69 / 'consumers/upload'
CONTROL = R69 / 'consumers/output_v1/baseline_observer'
DATASET = 'jarturo/casmi26-r70-parent-census-inputs'
KERNEL = 'jarturo/casmi26-r70-parent-census-cpu'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def build():
    if (HERE / 'launch_receipt.json').exists() or (HERE / 'launch.lock').exists():
        raise RuntimeError('A launch was attempted; reconcile before any rebuild')
    assert shutil.disk_usage(ROOT).free > 20 * 1024**3
    old = read(SOURCE / 'launch_manifest.json')
    assert sha(SOURCE / 'launch_manifest.json') == '71b164e1a7ba3f05b186cba3b9573e4f31e98f1c84eabffa976fbbd71f1031dc'
    done = read(CONTROL / 'r68_complete.json')
    assert sha(CONTROL / 'r68_complete.json') == '9920d73de00ab977e658c1180bee7203dc5ec0f0d370b3dbf6339ac183571fe8'
    upload, launch = HERE / 'upload', HERE / 'launch'
    upload.mkdir(exist_ok=True)
    launch.mkdir(exist_ok=True)
    common = ('public_0480.ipynb', 'queries.parquet', 'sample.csv', 'safe_manifest.json',
              'reference_mask.json', 'reference_identity_lookup.parquet', 'metric_key.py',
              'component_mask.py', 'legacy_mask.py', 'sitecustomize.py')
    for name in common:
        assert sha(SOURCE / name) == old['files'][name], name
        shutil.copy2(SOURCE / name, upload / name)
    for name in ('PROTOCOL.txt', 'census_runner.py'):
        shutil.copy2(HERE / name, upload / name)
    wheel_source = ROOT / 'research/r67_class3_generation_audit/source0480/frozen/cell_02.py'
    assert sha(wheel_source) == '0b72f1fbd6eeb6c58ed764b1894915f65e195db2b81b4452e81b12ecaab7d7ff'
    shutil.copy2(wheel_source, upload / 'rdkit_bootstrap.py')
    trace_path = CONTROL / 'r68_engine1_trace.jsonl'
    mask_path = CONTROL / 'r68_main_mask.json'
    for name in ('r68_engine1_trace.jsonl', 'r68_main_mask.json'):
        assert sha(CONTROL / name) == done['files'][name], name
    traces = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
    assert len(traces) == 40 and len({r['query_id'] for r in traces}) == 40
    query_audit = read(mask_path)['analog_seeds']['checks']
    audit_by_id = {r['query_id']: r for r in query_audit}
    parent_fields = ('sid', 'parent_rank', 'similarity', 'delta_da', 'tol_da',
                     'matching_combos', 'parent_smiles', 'max_steps', 'max_per_parent')
    expected = {
        'trace_sha256': sha(trace_path), 'mask_report_sha256': sha(mask_path),
        'expected_historical_parent_records': 235, 'queries': [],
        'answers_included': False, 'query_truth_mapping_included': False,
    }
    for r in traces:
        g = r['generation_audit']
        assert g['audit_complete'] and not g['observer_errors'] and not g['generation_exception']
        analog_count = audit_by_id[r['query_id']]['analog_count']
        assert analog_count == 100
        expected['queries'].append({
            'query_id': r['query_id'], 'target_mass': r['target_mass'],
            'parents': [{k: parent[k] for k in parent_fields} for parent in g['parents']],
            'accepted_total_cap_reached': g['accepted_total_cap_reached'],
            'analog_count': analog_count,
        })
    assert sum(len(q['parents']) for q in expected['queries']) == 235
    save(upload / 'expected_parents.json', expected)
    save(upload / 'dataset-metadata.json', {
        'id': DATASET, 'title': 'CASMI26 R70 Parent Census Inputs',
        'licenses': [{'name': 'other'}],
    })
    allowed = set(common) | {'PROTOCOL.txt', 'census_runner.py', 'rdkit_bootstrap.py',
                            'expected_parents.json', 'dataset-metadata.json', 'r70_manifest.json'}
    assert all(f.is_file() and f.name in allowed for f in upload.iterdir()), 'Unexpected payload file'
    files = {f.name: sha(f) for f in sorted(upload.iterdir())
             if f.name not in ('dataset-metadata.json', 'r70_manifest.json')}
    manifest = {
        'schema': 1, 'experiment': 'R70_PARENT_FEASIBILITY_CENSUS',
        'n_queries': 40, 'n_spectra': 137, 'private': True,
        'submission': False, 'models_loaded': False, 'labels_uploaded': False,
        'query_truth_mapping_uploaded': False, 'cpu_threads': 1, 'gpu': False,
        'query_columns': old['query_columns'], 'files': files,
        'protocol_sha256': files['PROTOCOL.txt'],
        'source_r69_manifest_sha256': sha(SOURCE / 'launch_manifest.json'),
        'source_r69_control_complete_sha256': sha(CONTROL / 'r68_complete.json'),
        'expected_historical_parent_records': 235,
        'minimum_queries_with_replacements_for_next_experiment': 8,
        'runner_timeout_seconds': 1800, 'wrapper_timeout_seconds': 2100,
    }
    save(upload / 'r70_manifest.json', manifest)
    digest = sha(upload / 'r70_manifest.json')
    template = (HERE / 'kernel_template.py').read_text(encoding='utf-8')
    assert template.count('__MANIFEST_SHA256__') == 1
    kernel = template.replace('__MANIFEST_SHA256__', digest)
    compile(kernel, 'r70_kernel.py', 'exec')
    (launch / 'kernel.py').write_text(kernel, encoding='utf-8')
    save(launch / 'kernel-metadata.json', {
        'id': KERNEL, 'title': 'CASMI26 R70 Parent Census CPU',
        'code_file': 'kernel.py', 'language': 'python', 'kernel_type': 'script',
        'is_private': True, 'enable_gpu': False, 'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': [
            'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets',
            'dmitriigluzdov/casmi26-natural-product-knowledge-table',
            'metric/rdkit-2026-3-3-wheel', DATASET,
        ],
        'competition_sources': ['enveda-CASMI26-molecule-id-mass-spectra'],
        'kernel_sources': [], 'model_sources': [],
    })
    receipt = {
        'utc': datetime.now(timezone.utc).isoformat(), 'status': 'BUILT_NOT_LAUNCHED',
        'ref': KERNEL, 'dataset': DATASET, 'manifest_sha256': digest,
        'kernel_sha256': sha(launch / 'kernel.py'),
        'metadata_sha256': sha(launch / 'kernel-metadata.json'),
        'builder_sha256': sha(__file__), 'runner_sha256': files['census_runner.py'],
        'wrapper_sha256': sha(HERE / 'kernel_template.py'),
        'payload_files': len(files), 'payload_bytes': sum((upload / n).stat().st_size for n in files),
        'expected_historical_parent_records': 235,
        'gpu': False, 'cpu_threads': 1, 'models_loaded': False,
        'labels_uploaded': False, 'submission': False,
    }
    save(HERE / 'BUILD.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    build()
