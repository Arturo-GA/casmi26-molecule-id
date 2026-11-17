"""Reconstruct B5 accounting and membership from frozen artifacts, without RDKit."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','ARROW_NUM_THREADS'):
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
SRC = ROOT/'experiments/g0_formula_census_20261116'
sys.path.insert(0, str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as controls
controls.MEMORY_LIMIT = 768*1024**2
RESOURCE = controls.resource_limits()
import numpy as np
import pyarrow.parquet as pq

N = 257924
STATES = ('OK','EMPTY_UNKNOWN','METRIC_UNKNOWN','DECODE_UNKNOWN','EXCEPTION_UNKNOWN')
TOKEN = re.compile(r'[A-Z]{14}\Z')
CAP = 0.


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    assert not path.exists(), 'Preserve audit result'
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def guard():
    assert time.process_time()-CPU0 < CAP, 'Audit budget exhausted'
    return controls.memory()


def valid(key):
    return isinstance(key, str) and TOKEN.fullmatch(key) is not None


def signature(value):
    if value is None:
        return None
    assert isinstance(value, list)
    result = tuple(tuple(v) for v in value)
    assert all(len(v)==2 and type(v[0]) is int and type(v[1]) is int and v[0]>=2 and v[1]>0 for v in result)
    assert tuple(sorted(result)) == result and len({v[0] for v in result}) == len(result)
    return result


def main():
    global CAP
    summary_path = SRC/'CANONICAL_SUMMARY.json'
    receipt_path = SRC/'data/CANONICAL_LAUNCH_RECEIPT.json'
    assert summary_path.exists() and receipt_path.exists(), 'Wait for final summary and launch receipt'
    assert not (HERE/'B5_AUDIT.json').exists(), 'Preserve completed audit'
    summary, receipt, freeze = load(summary_path), load(receipt_path), load(SRC/'CANONICAL_FREEZE.json')
    assert receipt['stop_reason'] is None and receipt['child_exit_code'] == 0
    prior = float(receipt['new_phase_cpu_seconds'])
    assert prior < 7200
    CAP = min(60., 7200-prior-5.)
    assert CAP > 2., 'No authorized CPU margin for independent audit'
    assert receipt['prior_new_phase_cpu_seconds'] == freeze['prior_new_phase_cpu_seconds'] == 27.71875
    assert receipt['historical_cpu_seconds'] == freeze['historical_cpu_seconds'] == 58.265625
    assert abs(prior-sum(receipt[k] for k in ('prior_new_phase_cpu_seconds','final_worker_cpu_seconds',
                                           'final_redirector_cpu_seconds','supervisor_cpu_seconds'))) < 1e-9
    assert freeze['resource_controls']['cpu_affinity_enforced'] and freeze['resource_controls']['process_memory_limit_enforced']
    assert 1 << freeze['resource_controls']['logical_cpu'] == receipt['requested_single_cpu_mask']
    assert receipt['observed_peak_working_set_bytes'] < int(1.8*1024**3)
    ready, ack = load(SRC/'data/CANONICAL_WORKER_READY.json'), load(SRC/'data/CANONICAL_WORKER_ACK.json')
    assert ready == ack and ready['pid'] == receipt['worker_pid'] and receipt['worker_nonce_handshake_verified']
    assert re.fullmatch('[0-9a-f]{32}', ready['nonce'])
    assert summary['resources']['prior_new_phase_cpu_seconds'] == 27.71875
    assert summary['resources']['new_phase_cpu_seconds'] == 27.71875+summary['resources']['curator_cpu_seconds']
    assert summary['resources']['new_phase_cpu_seconds'] <= prior+0.1

    paths = {'code_sha256':SRC/'canonical_census.py', 'protocol_sha256':SRC/'CANONICAL_PROTOCOL.txt',
             'launcher_sha256':SRC/'launch_canonical.ps1', 'amendment_sha256':SRC/'AMENDMENT_CPU_02_PHASE3B.txt',
             'metric_helper_sha256':ROOT/'tools/metric_key.py', 'parser_sha256':SRC/'formula_parser.py',
             'receipt_sha256':SRC/'data/PHASE3B_DOWNLOAD.json', 'plan_sha256':SRC/'data/PHASE3B_PLAN.json',
             'selected_ranges_sha256':SRC/'data/selected_smiles_ranges.npy',
             'body_sha256':SRC/'data/selected_smiles.bin', 'dictionary_sha256':SRC/'data/dictionary.bin',
             'flags_sha256':SRC/'data/dictionary_flags.npy',
             'target_sha256':ROOT/'experiments/g0_remaining_catalogues_20261116/data/target_membership_remaining_catalogues.parquet'}
    for field, path in paths.items():
        guard()
        assert sha(path) == freeze[field], 'Frozen source mismatch'
    for name, digest in freeze['original_artifact_sha256'].items():
        assert sha(SRC/name) == digest, 'Historical artifact changed'
    assert receipt['script_sha256'] == freeze['code_sha256'] and receipt['launcher_sha256'] == freeze['launcher_sha256']
    assert sha(SRC/'CANONICAL_FREEZE.json') == summary['freeze_sha256']
    audit_path, membership_path = SRC/'data/canonical_source_audit.jsonl', SRC/'data/target_membership_canonical.parquet'
    assert sha(audit_path) == summary['source_audit_sha256'] and sha(membership_path) == summary['target_output_sha256']
    audit_freeze = {'before_audit_values':True, 'code_sha256':sha(__file__), 'protocol_sha256':sha(HERE/'PROTOCOL.txt'),
                    'summary_sha256':sha(summary_path), 'receipt_sha256':sha(receipt_path),
                    'source_audit_sha256':summary['source_audit_sha256'], 'cpu_prior_final_seconds':prior,
                    'audit_cpu_cap_seconds':CAP, 'recanonicalization':False}
    save(HERE/'B5_AUDIT_FREEZE.json', audit_freeze)

    targets = pq.read_table(paths['target_sha256'], columns=['raw_key14','local_metric_key14'],
                            filters=[('any_remaining_catalogue_present','=',False)], use_threads=False).to_pylist()
    assert len(targets)==20
    for col in ('raw_key14','local_metric_key14'):
        assert len({r[col] for r in targets})==20 and all(valid(r[col]) for r in targets)
    target_tokens = {v for r in targets for v in r.values()}
    rows = np.load(paths['selected_ranges_sha256'], mmap_mode='r', allow_pickle=False)
    assert rows.shape==(N,) and np.all(rows['source_row'][1:]>rows['source_row'][:-1])
    assert np.count_nonzero(rows['status']!=0)==14410
    plan = load(paths['plan_sha256'])
    starts = np.array([r['start'] for r in plan['intervals']], dtype=np.int64)
    stops = np.array([r['stop'] for r in plan['intervals']], dtype=np.int64)
    dest = np.array([r['destination_start'] for r in plan['intervals']], dtype=np.int64)
    source_starts = rows['smiles_start'].astype(np.int64)+128
    source_stops = rows['smiles_stop'].astype(np.int64)+128
    indices = np.searchsorted(starts, source_starts, side='right')-1
    assert np.all(indices>=0) and np.all(source_stops<=stops[indices])
    local = dest[indices]+source_starts-starts[indices]
    sizes = source_stops-source_starts
    blob = np.memmap(paths['body_sha256'], dtype='u1', mode='r')
    counts = C.Counter({k:0 for k in summary['source_counts']})
    expected_fields = set(STATES)|{'examined_rows','unique_exact_texts_computed','exact_text_cache_hits','metric_unknown_rows',
        'raw_unknown_rows','parse_unknown_rows','actual_composition_unknown_rows','declared_composition_unknown_rows',
        'composition_comparable_rows','composition_agree_rows','composition_disagree_rows','raw_vs_metric_changed_rows',
        'target_alias_matching_rows','source_index_non_success_rows'}
    assert set(counts)==expected_fields
    by_reason, byte_cache, declarations = {}, {}, {}
    raw_keys, metric_keys = set(), set()
    with audit_path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            if i%512==0: guard()
            record = json.loads(line)
            assert i<N and record['selected_row_index']==i
            src = rows[i]
            for field, input_field in (('source_row','source_row'),('formula_id','formula_id'),('source_status','status'),
                                        ('source_reason','reason'),('dictionary_flag','dictionary_flag')):
                assert record[field]==int(src[input_field])
            start, size = int(local[i]), int(sizes[i])
            raw_bytes = bytes(blob[start:start+size])
            assert len(raw_bytes)==record['text_bytes']==size
            assert hashlib.sha256(raw_bytes).hexdigest()==record['text_sha256']
            raw, metric, state = record['derived_raw'], record['direct_metric'], record['state']
            assert raw is None or valid(raw)
            assert metric is None or valid(metric)
            assert state in STATES and type(record['parse_ok']) is bool
            actual, declared = signature(record['actual_signature']), signature(record['declared_signature'])
            values = (raw,metric,state,actual,record['parse_ok'])
            cache_hit = raw_bytes in byte_cache
            assert record['exact_text_cache_hit']==cache_hit
            if cache_hit: assert values==byte_cache[raw_bytes]
            else: byte_cache[raw_bytes]=values
            fid = record['formula_id']
            if fid in declarations: assert declarations[fid]==declared
            else: declarations[fid]=declared
            comparable = actual is not None and declared is not None
            agree, disagree = comparable and actual==declared, comparable and actual!=declared
            assert record['composition_comparable']==comparable and record['composition_agree']==agree and record['composition_disagree']==disagree
            hit = bool(target_tokens & {v for v in (raw,metric) if v})
            assert record['conservative_target_hit']==hit
            if raw: raw_keys.add(raw)
            if metric: metric_keys.add(metric)
            counts.update({'examined_rows':1, state:1, 'unique_exact_texts_computed':not cache_hit,
                'exact_text_cache_hits':cache_hit,'metric_unknown_rows':metric is None,'raw_unknown_rows':raw is None,
                'parse_unknown_rows':not record['parse_ok'],'actual_composition_unknown_rows':actual is None,
                'declared_composition_unknown_rows':declared is None,'composition_comparable_rows':comparable,
                'composition_agree_rows':agree,'composition_disagree_rows':disagree,
                'raw_vs_metric_changed_rows':bool(raw and metric and raw!=metric),'target_alias_matching_rows':hit,
                'source_index_non_success_rows':record['source_status']!=0})
            rc = by_reason.setdefault(str(record['source_reason']), C.Counter())
            rc.update({'examined_rows':1,'metric_unknown_rows':metric is None,'composition_disagree_rows':disagree,
                       'target_alias_matching_rows':hit})
    assert dict(counts)==summary['source_counts']
    assert {k:dict(v) for k,v in by_reason.items()}==summary['counts_by_selection_reason']
    examined = counts['examined_rows']
    assert examined==summary['examined_rows'] and N-examined==summary['unexamined_unknown_rows']
    assert sum(counts[s] for s in STATES)==examined
    assert len(raw_keys)==summary['distinct_derived_raw_keys'] and len(metric_keys)==summary['distinct_direct_metric_keys']
    assert summary['status']==('COMPLETE_SELECTED_CANONICAL_CENSUS_G0_NOT_PASSED' if examined==N
                               else 'CPU_CENSORED_SELECTED_CANONICAL_CENSUS_G0_NOT_PASSED')
    expected = {}
    for target in targets:
        r = dict(target)
        for name,col in (('raw','raw_key14'),('metric','local_metric_key14')):
            r[f'{name}_vs_derived_raw']=r[col] in raw_keys
            r[f'{name}_vs_direct_metric']=r[col] in metric_keys
        r['canonical_match']=r['local_metric_key14'] in metric_keys
        r['conservative_alias_match']=bool(set(target.values()) & (raw_keys|metric_keys))
        r['remaining_partial_absence']=not r['conservative_alias_match']
        r['source_unknown_rows']=counts['metric_unknown_rows']+N-examined
        r['T_Bstar_status']='UNKNOWN'
        expected[r['raw_key14']]=r
    observed = pq.read_table(membership_path,use_threads=False).to_pylist()
    assert len(observed)==20 and len({r['raw_key14'] for r in observed})==20
    assert {r['raw_key14']:r for r in observed}==expected
    for k,n in summary['target_counts'].items(): assert n==sum(r[k] for r in expected.values())
    assert summary['G0_passed'] is False and summary['C_T_L_global_absence_certified'] is False
    assert summary['excluded_index_rows_certified'] is False and summary['T_Bstar_unknown_identities']==20
    memory = guard()
    assert sha(__file__)==audit_freeze['code_sha256'] and sha(summary_path)==audit_freeze['summary_sha256']
    result = {'status':'PASS_INDEPENDENT_B5_ARTIFACT_AUDIT','examined_rows':examined,
        'unexamined_unknown_rows':N-examined,'selected_rows':N,'selected_status_unknown_rows':14410,
        'row_coordinate_duplicates':0,'exact_byte_cache_verified':True,'source_byte_hashes_verified':examined,
        'counts_by_reason_reconstructed':True,'target_counts_reconstructed':summary['target_counts'],
        'recanonicalization_calls':0,'source_text_decodes':0,'G0_passed':False,'T_Bstar_status':'UNKNOWN',
        'excluded_index_alignment_certified':False,'freeze_sha256':sha(HERE/'B5_AUDIT_FREEZE.json'),
        'resources':{'prior_new_phase_cpu_seconds_final':prior,'audit_cpu_seconds':time.process_time()-CPU0,
                     'new_phase_cpu_with_audit_seconds':prior+time.process_time()-CPU0,
                     'audit_cpu_limit_seconds':CAP,'wall_seconds':time.monotonic()-WALL0,
                     **memory,**RESOURCE,'gpu_hours':0,'cloud_usd':0}}
    assert result['resources']['new_phase_cpu_with_audit_seconds']<7200
    save(HERE/'B5_AUDIT.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    try: main()
    except Exception as error:
        print(json.dumps({'status':'AUDIT_STOPPED','error_type':type(error).__name__,
                          'detail':'No identities printed; inspect preserved artifacts and CPU allowance.'}),flush=True)
        raise SystemExit(1)
