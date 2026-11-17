"""Independent B7 artifact audit; never imports or reruns the census."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'ARROW_NUM_THREADS'):
    os.environ[name] = '1'
import time
CPU0, WALL0 = time.process_time(), time.monotonic()
import collections as C
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
B3 = ROOT / 'experiments/g0_remaining_catalogues_20261116'
B5 = ROOT / 'experiments/g0_formula_census_20261116'
sys.path.insert(0, str(ROOT / 'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT = 512 * 1024**2
CONTROLS = limits.resource_limits()
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

EXPECTED = [('coconut', 436389), ('pubchemlite', 385760), ('bio', 98433),
            ('pool', 710701), ('train_visible', 275810), ('natural_products', 153964),
            ('external_coverage', 782), ('external_additions', 84)]
CATEGORIES = ('decode_failure', 'invalid_type', 'empty_text', 'parse_failure',
              'different_heavy_composition', 'metric_unscorable', 'valid_key_nonmatch', 'exact_match')
AUXILIARY = {'rows', 'metric_attempts', 'unspecified_atom_fallback'}
KEY = re.compile('[A-Z]{14}\\Z')
SHA = re.compile('[0-9a-f]{64}\\Z')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    assert not path.exists(), 'Preserve audit output'
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def guard():
    assert time.process_time() - CPU0 < 120, 'Audit CPU ceiling'
    return limits.memory()


def valid(value):
    return isinstance(value, str) and KEY.fullmatch(value) is not None


def rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def main():
    assert (HERE / 'SUMMARY.json').exists() and (HERE / 'LAUNCH_RECEIPT.json').exists(), 'Census still running'
    assert not (HERE / 'VALIDATION.json').exists(), 'Preserve validation'
    summary = load(HERE / 'SUMMARY.json')
    freeze = load(HERE / 'FREEZE.json')
    launch = load(HERE / 'LAUNCH_RECEIPT.json')
    assert summary['freeze_sha256'] == digest(HERE / 'FREEZE.json')
    for field, path in [('code_sha256', HERE / 'census.py'), ('protocol_sha256', HERE / 'PROTOCOL.txt'),
                        ('launcher_sha256', HERE / 'launch.ps1'), ('metric_helper_sha256', ROOT / 'tools/metric_key.py'),
                        ('restricted_loader_sha256', B3 / 'safe_metadata.py'),
                        ('provenance_sha256', B3 / 'PROVENANCE_VALIDATION.json'),
                        ('b3_summary_sha256', B3 / 'summary.json'), ('schemas_sha256', B3 / 'schemas.json'),
                        ('dictionary_census_sha256', B5 / 'DICTIONARY_CENSUS.json')]:
        guard()
        assert digest(path) == freeze[field], 'Frozen input changed'
    assert [(r['name'], r['rows']) for r in freeze['sources']] == EXPECTED
    for pin in freeze['sources']:
        guard()
        assert digest(ROOT / pin['path']) == pin['sha256'], 'Source bytes changed'
    assert digest(B3 / 'data/assets/casmi-chebi-lmsd-structures/bio_meta.pkl') == freeze['bio_duplicate_sha256']
    assert load(B3 / 'summary.json')['parity']['bio_pickle_parquet_key_smiles_exact_row_order']
    alias_path = B5 / 'data/target_signature_aliases.parquet'
    assert digest(alias_path) == freeze['alias_sha256']
    for field, path in [('target_output_sha256', HERE / 'data/target_membership.parquet'),
                        ('possible_rows_sha256', HERE / 'data/possible_rows.jsonl'),
                        ('matched_rows_sha256', HERE / 'data/matched_rows.jsonl')]:
        assert digest(path) == summary[field], 'Census output changed'
    audit_freeze = {'before_private_audit_values': True, 'code_sha256': digest(__file__),
                    'positive_check_code_sha256': digest(HERE / 'positive_check.py'),
                    'audit_protocol_sha256': digest(HERE / 'AUDIT_PROTOCOL.txt'),
                    'summary_sha256': digest(HERE / 'SUMMARY.json'),
                    'launch_receipt_sha256': digest(HERE / 'LAUNCH_RECEIPT.json'),
                    'census_freeze_sha256': digest(HERE / 'FREEZE.json')}
    save(HERE / 'AUDIT_FREEZE.json', audit_freeze)

    ready, ack = load(HERE / 'data/WORKER_READY.json'), load(HERE / 'data/WORKER_ACK.json')
    assert ready == ack and ready['pid'] == launch['worker_pid']
    assert re.fullmatch('[0-9a-f]{32}', ready['nonce'])
    assert launch['worker_nonce_handshake_verified'] is True
    assert launch['script_sha256'] == freeze['code_sha256']
    assert launch['launcher_sha256'] == freeze['launcher_sha256']
    assert launch['worker_pid'] > 0 and launch['launcher_pid'] > 0
    mask = launch['requested_single_cpu_mask']
    assert isinstance(mask, int) and mask > 0 and mask & (mask - 1) == 0
    enforcement = freeze['resource_enforcement']
    assert enforcement['cpu_affinity_enforced'] and enforcement['process_memory_limit_enforced']
    assert 1 << enforcement['logical_cpu'] == mask
    assert enforcement['process_memory_limit_bytes'] == 1600000000
    assert launch['cpu_declared_cap_seconds'] == freeze['cpu_limit_seconds'] == 1800
    assert 0 <= summary['cpu_seconds'] < 1800
    assert 0 <= launch['last_observed_child_total_cpu_seconds'] < 1800
    assert summary['peak_working_set_bytes'] < 1800000000
    assert launch['observed_peak_working_set_bytes'] < 1800000000
    assert summary['cpu_cores'] == 1 and summary['gpu_hours'] == summary['cloud_usd'] == 0
    assert summary['new_download_bytes'] == 0 and not summary['model_training'] and not summary['scores_computed']
    if summary['status'] == 'COMPLETE':
        assert launch['child_exit_code'] == 0 and launch['stop_reason'] is None
    else:
        assert summary['status'] == 'INCOMPLETE'

    aliases = pq.read_table(alias_path, columns=['raw_key14', 'local_metric_key14'], use_threads=False).to_pylist()
    targets = {}
    for record in aliases:
        raw, metric = record['raw_key14'], record['local_metric_key14']
        assert valid(raw) and valid(metric)
        if raw in targets:
            assert targets[raw] == metric
        targets[raw] = metric
    assert len(targets) == summary['target_identities'] == 20
    by_metric = C.defaultdict(set)
    for raw, metric in targets.items():
        by_metric[metric].add(raw)

    reported = summary['sources']
    assert [r['source'] for r in reported] == [s for s, _ in EXPECTED[:len(reported)]]
    counts = {}
    source_order = {name: i for i, (name, _) in enumerate(EXPECTED)}
    expected_sizes = dict(EXPECTED)
    for i, record in enumerate(reported):
        name, cnt = record['source'], record['counts']
        assert not set(cnt) - set(CATEGORIES) - AUXILIARY
        assert all(type(n) is int and n >= 0 for n in cnt.values())
        assert sum(cnt.get(c, 0) for c in CATEGORIES) == cnt['rows']
        assert cnt.get('metric_attempts', 0) == sum(cnt.get(c, 0) for c in ('metric_unscorable', 'valid_key_nonmatch', 'exact_match'))
        assert cnt.get('unspecified_atom_fallback', 0) <= cnt.get('metric_attempts', 0)
        assert cnt['rows'] <= expected_sizes[name]
        if record['complete']:
            assert cnt['rows'] == record['expected_rows'] == expected_sizes[name]
        else:
            assert i == len(reported) - 1 and summary['status'] == 'INCOMPLETE'
        counts[name] = cnt
    examined = sum(c['rows'] for c in counts.values())
    assert examined == summary['rows_examined'] <= summary['rows_expected'] == sum(expected_sizes.values()) == 2061923
    if summary['status'] == 'COMPLETE':
        assert len(reported) == 8 and examined == 2061923

    observed = C.defaultdict(C.Counter)
    positives = {}
    source_hits = C.defaultdict(set)
    previous = (-1, -1)
    for record in rows(HERE / 'data/possible_rows.jsonl'):
        guard()
        source, row = record['source'], record['row']
        assert source in counts and type(row) is int and 0 <= row < counts[source]['rows']
        position = (source_order[source], row)
        assert position > previous, 'Duplicate or unordered possible row'
        previous = position
        category, key = record['category'], record['metric_key']
        assert category in CATEGORIES and category != 'different_heavy_composition'
        sha = record['smiles_sha256']
        assert sha is None or isinstance(sha, str) and SHA.fullmatch(sha)
        if category in ('exact_match', 'valid_key_nonmatch'):
            assert valid(key) and sha is not None
        if category == 'exact_match':
            assert key in by_metric
            positives[(source, row)] = record
            source_hits[source].update(by_metric[key])
        else:
            assert key not in by_metric
        observed[source][category] += 1
    for source, cnt in counts.items():
        for category in CATEGORIES:
            if category != 'different_heavy_composition':
                assert observed[source][category] == cnt.get(category, 0), 'Possible cache category count'
        assert sum(observed[source].values()) == cnt['rows'] - cnt.get('different_heavy_composition', 0)
    expected_matches = {(source, row, raw) for (source, row), record in positives.items() for raw in by_metric[record['metric_key']]}
    matched = set()
    for record in rows(HERE / 'data/matched_rows.jsonl'):
        guard()
        source, row, raw = record['source'], record['row'], record['target_raw_key14']
        token = (source, row, raw)
        assert token in expected_matches and token not in matched
        assert {k: v for k, v in record.items() if k != 'target_raw_key14'} == positives[(source, row)]
        matched.add(token)
    assert matched == expected_matches
    all_hits = set().union(*source_hits.values()) if source_hits else set()
    for record in reported:
        assert record['target_identities_present'] == len(source_hits[record['source']])
    output = pq.read_table(HERE / 'data/target_membership.parquet', use_threads=False).to_pylist()
    assert len(output) == 20 and {r['raw_key14'] for r in output} == set(targets)
    for record in output:
        assert record['present_in_examined_local_smiles'] == (record['raw_key14'] in all_hits)
        assert record['absence_certified'] is False and record['T_Bstar_status'] == 'UNKNOWN'
    assert len(all_hits) == summary['target_identities_present']
    assert 20 - len(all_hits) == summary['targets_without_observed_match']
    assert summary['G0_passed'] is False and summary['T_Bstar_status'] == 'UNKNOWN'

    from positive_check import check_positives
    positive = check_positives(ROOT, HERE, freeze, positives, guard)
    save(HERE / 'POSITIVE_CHECK.json', positive)
    assert digest(__file__) == audit_freeze['code_sha256']
    assert digest(HERE / 'positive_check.py') == audit_freeze['positive_check_code_sha256']
    assert digest(HERE / 'SUMMARY.json') == audit_freeze['summary_sha256']
    mem = guard()
    result = {'status': 'PASS_INDEPENDENT_ARTIFACT_AUDIT', 'census_status': summary['status'],
              'source_count_reported': len(reported), 'rows_expected': 2061923, 'rows_examined': examined,
              'rows_unexamined': 2061923 - examined,
              'possible_rows_verified': sum(sum(c.values()) for c in observed.values()),
              'positive_source_rows': len(positives), 'positive_target_row_links': len(matched),
              'target_identities': 20, 'target_identities_present': len(all_hits),
              'target_identities_without_observed_match': 20 - len(all_hits),
              'category_sums_exclude_auxiliary_counters': True, 'cache_duplicate_rows': 0,
              'exact_membership_reconstructed': True, 'negative_rows_recanonicalized': 0,
              'positive_check_status': positive['status'], 'worker_handshake_verified': True,
              'worker_differs_from_redirector': launch['worker_pid'] != launch['launcher_pid'],
              'census_cpu_seconds': summary['cpu_seconds'],
              'watchdog_last_observed_cpu_seconds': launch['last_observed_child_total_cpu_seconds'],
              'watchdog_is_sampled_not_exact_final_cpu': True,
              'previous_pre_source_attempt_cpu_unmeasured': (HERE / 'ATTEMPT_01.json').exists(),
              'summary_sha256': audit_freeze['summary_sha256'],
              'launch_receipt_sha256': audit_freeze['launch_receipt_sha256'],
              'audit_freeze_sha256': digest(HERE / 'AUDIT_FREEZE.json'),
              'positive_check_sha256': digest(HERE / 'POSITIVE_CHECK.json'),
              'G0_passed': False, 'T_Bstar_status': 'UNKNOWN', 'global_absence_certified': False,
              'resources': {'audit_cpu_seconds': time.process_time() - CPU0,
                            'wall_seconds': time.monotonic() - WALL0,
                            **mem, **CONTROLS, 'gpu_hours': 0, 'cloud_usd': 0, 'new_download_bytes': 0}}
    save(HERE / 'VALIDATION.json', result)
    text = ('B7: auditoría independiente PASS.\n'
            f'Censo: {summary["status"]}; {examined:,} de 2,061,923 filas en {len(reported)} fuentes.\n'
            f'Filas positivas: {len(positives)}; identidades objetivo presentes: {len(all_hits)} de 20.\n'
            f'Control del original positivo: {positive["status"]}.\n'
            'Cobertura/categorías/cache/cruces exactos/hashes y PID real verificados.\n'
            'Contadores auxiliares no se suman como filas; negativos no se recanonicalizan.\n'
            f'CPU de auditoría adicional: {result["resources"]["audit_cpu_seconds"]:.6f} s.\n'
            'Watchdog muestreado; intento previo sin fuentes conserva CPU no medida.\n'
            'G0 no superado. Los negativos dependen de cobertura/parseabilidad/helper; T_Bstar UNKNOWN.\n'
            'COCONUT/pool: hash local completo, vínculo al montaje por extremos; sin claim C/T/L global.\n')
    assert not (HERE / 'RESULTS.txt').exists()
    (HERE / 'RESULTS.txt').write_text(text, encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(json.dumps({'status': 'AUDIT_STOPPED', 'error_type': type(error).__name__,
                          'detail': 'No identities printed; preserve artifacts for review.'}), flush=True)
        raise SystemExit(1)
