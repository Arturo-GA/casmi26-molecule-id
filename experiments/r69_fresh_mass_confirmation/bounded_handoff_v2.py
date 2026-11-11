"""One bounded R69 handoff: CPU gate -> control -> treatment -> freeze, no labels.

Never retries a failed/ambiguous push, never submits to the competition, and
never starts a second coordinator. Each stage must pass the frozen audit.
"""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from datetime import datetime, timezone
import hashlib
import json
import csv
import math
import shutil
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
CONSUMERS = HERE / 'consumers'
MAX_FILE = 30 * 2**20


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    path = Path(path)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, indent=2, default=str)+'\n', encoding='utf-8')
    temp.replace(path)


def validate_cpu(report, payload, *, binding_certificate=None):
    """Pure gate: no scores, labels, quotas or remote calls."""
    payload = Path(payload)
    if binding_certificate is not None:
        certificate=binding_certificate
        assert certificate['status']=='PASS_EXACT_R69_CPU_RECEIPT_BINDING_INHERITANCE'
        assert certificate['binding_mode']=='INHERITED_FROM_EXACT_DIAGNOSTIC_EXPLICIT_MASK'
        assert certificate['original_report_modified'] is False
        canonical=json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        assert hashlib.sha256(canonical).hexdigest()==certificate['report_canonical_sha256'], 'Certificate binds only exact original report'
        assert certificate['report_sha256']=='3f29cddeccb2d38649f2be235abd732ba7e12ba52e42a5457020a36b4bbb0d2a'
        assert certificate['completion_sha256']=='a6cde4a45d088d5cc414c2a294410bd696f860fb5d4fe23280bc331072ac6189'
        assert certificate['kernel_sha256']=='c2544d9c50720ca9fd8530453ae889e7d827a980bc095dda4961e88e87d0374e'
        assert certificate['diagnostic_sha256']==report['diagnostic_script_sha256']=='e08e842b7f66d976fde524c41f8df619f9fbcbf1bbab8b949bfc2ac0809ca70e'
        assert certificate['policy_sha256']==report['bindings']['production_policy_sha256']=='40bb88d743a28bc220ddb6a0e7e70a300c69fd16b9affb8afa26c5d675d4610a'
        assert certificate['payload_manifest_sha256']==report['bindings']['payload_manifest_sha256']
        assert certificate['input_sha256']==report['bindings']['input_sha256']
        receipts=[w['production_filter_receipt'] for w in report['windows']]
        receipts += [r for w in report['windows'] for r in w['main_pool']['receipts']]
        assert len(receipts)==certificate['receipt_count']==certificate['null_pair_count']==80
        assert all(r['mask_sha256'] is None and r['lookup_sha256'] is None for r in receipts), 'Only exact all-null logging profile is certified'
    assert report['protocol'] == 'R69_REAL_CATALOGUE_PREFLIGHT_V1'
    assert report['status'] == 'COMPLETE_CPU_DIAGNOSIS' and report['validation_gate_passed'] is True
    assert report['completed_windows'] == report['expected_windows'] == 40
    assert report['remaining_indices'] == [] and report['error'] is None
    for key in ('answers_loaded','query_truth_mapping_loaded','models_loaded','gpu_used','predictions_generated','submission','scientific_policy_changed'):
        assert report[key] is False, key
    assert all(value == 0 for value in report['scientific_policy_faults'].values())
    required = {'parser_valid_unkeyable','unhandled_unkeyable','coercion_fault','identity_disagreement'}
    assert required <= set(report['scientific_policy_faults'])
    bindings = report['bindings']
    assert bindings['payload_manifest_sha256'] == sha(payload/'launch_manifest.json')
    for name in ('queries.parquet','sample.csv','reference_mask.json','reference_identity_lookup.parquet',
                 'metric_key.py','component_mask.py','safe_manifest.json','public_0480.ipynb'):
        assert bindings['input_sha256'][name] == sha(payload/name), name
    assert bindings['production_policy_sha256'] == sha(CONSUMERS/'upload/pubchem_mask.py')
    windows = report['windows']
    assert len(windows) == 40 and {w['query_index'] for w in windows} == set(range(40))
    with (payload/'sample.csv').open(newline='',encoding='utf-8') as handle:
        ids = [row['molecule_id'] for row in csv.DictReader(handle)]
    assert len(ids)==len(set(ids))==40
    assert {w['query_id'] for w in windows}==set(ids)
    assert report['current_run_partial_rows']==0 and not report['controlled_budget_stop']
    mask_digest=sha(payload/'reference_mask.json')
    lookup_digest=sha(payload/'reference_identity_lookup.parquet')
    def check_filter(receipt):
        assert receipt['remaining_forbidden']==0 and receipt['query_mapping_loaded'] is False
        assert receipt['rows_before']==receipt['rows_after']+receipt['removed']
        assert min(receipt['rows_before'],receipt['rows_after'],receipt['removed'])>=0
        if binding_certificate is not None:
            # Original receipt stays unchanged; provenance is inherited explicitly.
            assert receipt['mask_sha256'] is None and receipt['lookup_sha256'] is None
            assert binding_certificate['mask_sha256']==mask_digest
            assert binding_certificate['lookup_sha256']==lookup_digest
        else:
            assert receipt['mask_sha256']==mask_digest
            assert receipt['lookup_sha256']==lookup_digest
    for window in windows:
        assert window['production_filter_checked'] is True
        assert window['main_pool']['production_filter_checked'] is True
        assert math.isfinite(window['target_mass']) and window['target_mass']>0
        assert float(window['target_mass']).hex()==window['target_mass_hex']
        counts=window['counts'];receipt=window['production_filter_receipt']
        assert all(counts.get(key,0)==0 for key in required)
        assert receipt['stage']=='pubchem_before_pass1'
        assert receipt['before_selection'] is True
        assert receipt['aligned_prior_names']==window['aligned_prior_names']
        assert receipt['parser_invalid_policy']=='preserve_row_and_prior_for_original_rejection'
        assert receipt['parser_valid_unkeyable_policy']=='fail_closed'
        check_filter(receipt)
        assert counts.get('rows',0)==receipt['rows_before']==sum(s['rows'] for s in window['stores'])
        assert counts.get('withdrawn_rows',0)==receipt['removed']
        assert counts.get('parser_invalid_deferred',0)==receipt['parser_invalid_deferred']
        assert all(s['rows']==s['end']-s['start']>=0 for s in window['stores'])
        assert set(window['aligned_prior_names'])==set(window['prior_shapes'])
        assert all(shape==[counts.get('rows',0)] for shape in window['prior_shapes'].values())
        pool=window['main_pool'];receipts=pool['receipts'];signatures=pool['windows']
        assert len(receipts)==len(signatures) and len(receipts) in (1,2)
        assert receipts[0]['ppm']==10.0
        assert len(receipts)==1 or (receipts[1]['ppm']==30.0 and receipts[0]['rows_after']==0)
        for item,signature in zip(receipts,signatures):
            check_filter(item)
            assert item['preserve_original_indices'] is True
            assert item['rows_before']==signature['rows']==signature['end']-signature['start']
            assert item['ppm']==signature['ppm']
        assert pool['retained_rows']==receipts[-1]['rows_after']
    return dict(status='PASS_REAL40_CPU_RELEASE_GATE', utc=now(), queries=40,
                query_sha256=sha(payload/'queries.parquet'), mask_sha256=sha(payload/'reference_mask.json'),
                policy_sha256=bindings['production_policy_sha256'], outcome_metrics_computed=False,
                receipt_binding_mode='DIRECT_PER_RECEIPT' if binding_certificate is None else binding_certificate['binding_mode'],
                receipt_hash_fields_modified=False,
                inherited_binding_certificate_used=binding_certificate is not None)


def validate_cpu_completion(completion, report, build):
    assert completion['protocol']=='R69_CPU_PREFLIGHT_WRAPPER_V1'
    assert completion['status']=='COMPLETE_VALIDATED' and completion['completed_windows']==40
    assert completion['kernel_sha256']==build['kernel_sha256']
    assert completion['source_sha256']==build['source_sha256']
    assert report['diagnostic_script_sha256']==build['source_sha256']['diagnostic.py']
    assert completion['payload_manifest_sha256']==build['dataset_manifest_sha256']
    assert completion['parser_defer_parity_receipt_sha256']==build['source_sha256']['parser_defer_parity_receipt.json']
    for key in ('gpu_used','models_loaded','answers_loaded','submission'):
        assert completion[key] is False


def validate_consumer(folder, arm, build):
    """Independent receipt/source/cache consistency gate; no accuracy evaluation."""
    folder = Path(folder)
    done = read(folder/'r68_complete.json')
    assert done['status'] == 'COMPLETE_FULL0480_MASKED_ARM' and done['arm'] == arm
    assert done['queries'] == 40 and done['n_spectra'] == 137
    assert done['research_only'] and not done['labels_loaded'] and not done['submission']
    assert done['engine2_computation_executed_this_run'] is False
    required={'r68_predictions.jsonl','r68_runtime_audit.json','r68_engine1_trace.jsonl',
              'r68_main_mask.json','r68_engine2_mask.json','r68_engine2_reuse.json','eng_lists.json',
              'r68_pubchem_source_patch.json','r68_backfill_source_patch.json','r68_frozen_recovery_check.json',
              'r68_legacy_integrity.json','r68_executed_sources.json','r68_executed_frozen_cells.json',
              'r68_source_preflight.json','submission.csv','neural_candidate_features.parquet',
              'frozen_candidate_evidence.parquet','outsider_evidence.parquet','v43_execution_receipt.json',
              'candidate_audit.csv','engine2_reused/engine2_cache_freeze.json'}
    assert required<=set(done['files']), 'Missing committed consumer artifact'
    freeze=read(CONSUMERS/'upload/engine2_cache_freeze.json')
    for name,digest in freeze['origin']['files'].items():
        exported='engine2_reused/'+name
        assert done['files'].get(exported)==digest,'Missing/changed inherited artifact: '+name
    assert done['files']['engine2_reused/engine2_cache_freeze.json']==sha(CONSUMERS/'upload/engine2_cache_freeze.json')
    for name, digest in done['files'].items():
        assert sha(folder/name) == digest, name
    runtime = read(folder/'r68_runtime_audit.json')
    manifest = read(CONSUMERS/'upload/launch_manifest.json')
    assert runtime['status'] == 'PASS_FULL0480_MASKED_INTEGRATION'
    assert runtime['arm']==arm
    assert runtime['n_queries'] == 40 and runtime['n_spectra'] == 137
    assert runtime['payload_manifest_sha256'] == build['manifest_sha256']
    assert runtime['source_sha256'] == manifest['source_sha256']
    assert runtime['query_sha256'] == sha(CONSUMERS/'upload/queries.parquet')
    assert runtime['mask_sha256'] == manifest['mask_sha256']
    assert runtime['answers_loaded'] is False and runtime['submission'] is False
    assert runtime['new_experimental_training'] is False
    assert runtime['original_public_ranker_refit_executed_this_run'] is False
    assert runtime['research_only'] is True and runtime['submission_eligibility_established'] is False
    assert runtime['upstream_ranker_generation_provenance_fully_resolved'] is False
    assert runtime['full_integrity']['faults'] == []
    assert runtime['full_integrity']['queries'] == 40
    assert runtime['weights_unchanged'] and runtime['prior_weights_unchanged']
    expected_sources={n:h for n,h in manifest['files'].items() if n.endswith('.py')}
    sources=read(folder/'r68_executed_sources.json')
    assert sources['arm']==arm and sources['payload_manifest_sha256']==build['manifest_sha256']
    assert sources['payload_source_sha256']==runtime['runtime_source_sha256']==expected_sources
    channels=runtime['channels']
    assert {'main_library','external_library','main_pool','analog_seeds','engine2','pubchem','dreams','outsiders'}<=set(channels)
    for name in ('main_library','external_library','main_pool','analog_seeds','pubchem'):
        assert channels[name]['status']=='PASS' and channels[name]['remaining_forbidden']==0,name
    for name in ('main_library','external_library'):
        item=channels[name];assert item['rows_before']==item['removed']+item['rows_after']
    assert channels['outsiders']['remaining_forbidden_retrieved']==0
    assert channels['engine2']['status']=='PASS_ENGINE2_RETRIEVAL_MASK'
    assert channels['dreams']['remaining_forbidden']==0
    records=channels['pubchem']['records']
    assert sum(r['stage']=='pubchem_before_pass1' for r in records)==40
    for row in records:
        assert row['remaining_forbidden']==0 and row['query_mapping_loaded'] is False
        assert row['rows_before']==row['removed']+row['rows_after']
        assert row['mask_sha256']==manifest['mask_sha256']
    assert runtime['engine2_execution_mode'] == 'REUSED_SEALED_R69_SINGLE_ORIGIN'
    reuse = read(folder/'r68_engine2_reuse.json')
    assert reuse['computation_executed_this_run'] is False and reuse['loader_executed_this_run'] is True
    assert reuse['candidate_count'] == 1387 and reuse['queries'] == 40
    assert reuse['remaining_forbidden'] == 0
    assert reuse['arm']==arm and reuse['single_computation'] is True and reuse['cross_run_equality_tested'] is False
    assert reuse['same_fixed_origin'] is True
    assert reuse['current_payload_manifest_sha256']==build['manifest_sha256']
    assert reuse['cache_sha256'] == sha(CONSUMERS/'upload/engine2_cached_lists.json')
    assert sha(folder/'eng_lists.json') == reuse['cache_sha256']
    actual = read(folder/'r68_executed_frozen_cells.json')
    preflight = read(folder/'r68_source_preflight.json')
    expected = read(CONSUMERS/'source_preflight_build.json')
    assert preflight['cells'] == expected['cells']
    assert preflight['patched_runner_sha256'] == expected['patched_runner_sha256']
    for row in preflight['cells']:
        assert [r for r in actual if r['cell'] == row['cell']] == [row]
    with (CONSUMERS/'upload/sample.csv').open(newline='',encoding='utf-8') as handle:
        ids=[r['molecule_id'] for r in csv.DictReader(handle)]
    with (folder/'submission.csv').open(newline='',encoding='utf-8') as handle:
        final=list(csv.DictReader(handle))
    assert [r['molecule_id'] for r in final]==ids and len(ids)==40
    assert runtime['full_integrity']['final_sha256']==sha(folder/'submission.csv')
    traces=[json.loads(line) for line in (folder/'r68_engine1_trace.jsonl').read_text().splitlines()]
    predictions=[json.loads(line) for line in (folder/'r68_predictions.jsonl').read_text().splitlines()]
    assert len(traces)==len(predictions)==40
    assert {r['query_id'] for r in traces}=={r['query_id'] for r in predictions}==set(ids)
    prediction_map={r['query_id']:r for r in predictions}
    for row in traces+predictions:
        assert row['arm']==arm and row['generation_audit']['audit_complete'] is True
    for row in final:
        values=row['smiles'].split(';');pred=prediction_map[row['molecule_id']]['final_top25']
        assert 1<=len(values)<=25 and all(values)
        assert [item['smiles'] for item in pred]==values
        assert [item['rank'] for item in pred]==list(range(1,len(values)+1))
        assert len({item['key'] for item in pred})==len(values)
    return dict(utc=now(), status='PASS_CONSUMER_HANDOFF_TECHNICAL_GATE', arm=arm,
                complete_sha256=sha(folder/'r68_complete.json'), manifest_sha256=build['manifest_sha256'],
                cache_sha256=reuse['cache_sha256'], queries=40, labels_loaded=False,
                scientific_evaluation_done=False, research_only=True)


def fetch(api, ref, version, folder, name, expected=None):
    import requests
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
    relative = Path(name)
    assert not relative.is_absolute() and '..' not in relative.parts
    target = Path(folder)/relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if expected:
            assert sha(target) == expected
        return target
    assert shutil.disk_usage(HERE).free >= 20*2**30 + MAX_FILE, 'Preserve20GiB local free disk'
    req = ApiDownloadKernelOutputRequest()
    req.owner_slug, req.kernel_slug = ref.split('/')
    req.version_number = version
    req.file_path = name
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.download_kernel_output(req)
    if not isinstance(response, requests.Response):
        response = requests.get(response.url, stream=True, timeout=90)
    response.raise_for_status()
    temporary = target.with_name(target.name+'.part')
    size = 0
    with response, temporary.open('wb') as output:
        for data in response.iter_content(1<<20):
            size += len(data)
            assert size <= MAX_FILE
            output.write(data)
    if expected:
        assert sha(temporary) == expected, name
    temporary.replace(target)
    return target


def main(config_sha):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest
    config_path = HERE/'HANDOFF_READY_V2.json'
    assert sha(config_path) == config_sha
    config = read(config_path)
    assert config['status'] == 'READY_FOR_BOUNDED_R69_HANDOFF'
    assert sha(Path(__file__)) == config['coordinator_sha256']
    assert sha(CONSUMERS/'BUILD.json') == config['consumer_build_sha256']
    pinned_build=read(CONSUMERS/'BUILD.json')
    assert sha(CONSUMERS/'upload/launch_manifest.json')==config['consumer_manifest_sha256']==pinned_build['manifest_sha256']
    pinned_manifest=read(CONSUMERS/'upload/launch_manifest.json')
    for name,digest in pinned_manifest['files'].items():
        assert sha(CONSUMERS/'upload'/name)==digest,name
    cpu_build_path=HERE/config['cpu_build_relative_path']
    assert cpu_build_path.resolve().is_relative_to((HERE/'pubchem_preflight/revisions').resolve())
    assert sha(cpu_build_path) == config['cpu_build_sha256']
    cpu_build=read(cpu_build_path)
    assert sha(HERE/config['review_path']) == config['review_sha256']
    review=read(HERE/config['review_path'])
    assert review['status'].startswith('PASS_') and review['controller_sha256']==sha(Path(__file__))
    assert sha(CONSUMERS/'remote_verify/launch_manifest.json') == config['consumer_manifest_sha256']
    assert read(CONSUMERS/'remote_verify/dataset-metadata.json')['info']['isPrivate'] is True
    old_state=read(HERE/'handoff_state.json');old_exit=read(HERE/'handoff_exit.json')
    assert old_state['status']==old_exit['status']=='STOPPED_RECONCILE_BEFORE_ANY_RETRY'
    assert old_state['stage']=='CPU_INPUT_GATE' and old_state['gpu_launches']==0
    assert old_state['pid']==old_exit['pid']
    certificate_path=HERE/config['binding_certificate_path']
    assert sha(certificate_path)==config['binding_certificate_sha256']
    certificate=read(certificate_path)
    assert len(certificate['independent_reviews'])==2
    assert {item['path'] for item in certificate['independent_reviews']}=={
        'pubchem_preflight/checks/CPU_ACTUAL_AUDIT.json', 'checks/CPU_NULL_BINDING_SOURCE_REVIEW.json'}
    for item in certificate['independent_reviews']:
        assert sha(HERE/item['path'])==item['sha256']
        source_review=read(HERE/item['path'])
        assert source_review['status'].startswith('PASS_')
        for field in ('report_sha256','completion_sha256','kernel_sha256','diagnostic_sha256',
                      'payload_manifest_sha256','input_sha256'):
            assert source_review[field]==certificate[field],field
        assert source_review.get('policy_sha256',source_review.get('production_policy_sha256'))==certificate['policy_sha256']
    lock_path = HERE/'handoff_v2.lock'
    fd = os.open(lock_path, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd, json.dumps(dict(pid=os.getpid(), utc=now(), config_sha256=config_sha)).encode())
    os.close(fd)
    state_path = HERE/'handoff_v2_state.json'
    state = dict(utc=now(), status='RUNNING', pid=os.getpid(), config_sha256=config_sha,
                 stage='CPU_INPUT_GATE', gpu_launches=0, submission=False, labels_loaded=False)
    save(state_path, state)
    deadline = time.monotonic()+10*3600
    api = KaggleApi()

    def update(**values):
        state.update(utc=now(), **values)
        save(state_path, state)
        print(json.dumps(state, default=str), flush=True)

    def wait(ref):
        previous = None
        while time.monotonic() < deadline:
            status = str(api.kernels_status(ref).status)
            if status != previous:
                update(remote=ref, remote_status=status)
                previous = status
            if status.endswith('.COMPLETE'):
                return
            if not status.endswith(('.RUNNING','.QUEUED','.NEW_SCRIPT')):
                raise RuntimeError('Remote stage ended without COMPLETE: '+status)
            time.sleep(60)
        raise TimeoutError('Bounded10h handoff deadline; no further launch')

    try:
        api.authenticate()
        cpu_ref, cpu_version = config['cpu_kernel'], config['cpu_version']
        wait(cpu_ref)
        output = HERE/'pubchem_preflight/output_v1'
        completion = read(fetch(api,cpu_ref,cpu_version,output,'r69_cpu_complete.json'))
        assert completion['status'] == 'COMPLETE_VALIDATED', completion['status']
        report_path = fetch(api,cpu_ref,cpu_version,output,'r69_pubchem_preflight.json',completion['report_sha256'])
        report = read(report_path)
        validate_cpu_completion(completion,report,cpu_build)
        assert sha(report_path)==certificate['report_sha256']
        assert sha(output/'r69_cpu_complete.json')==certificate['completion_sha256']
        assert completion['kernel_sha256']==certificate['kernel_sha256']
        gate = validate_cpu(report,HERE/'upload',binding_certificate=certificate)
        gate['binding_certificate_sha256']=sha(certificate_path)
        gate.update(report_sha256=sha(report_path), cpu_complete_sha256=sha(output/'r69_cpu_complete.json'),
                    cpu_ref=cpu_ref, cpu_version=cpu_version)
        save(HERE/'GPU_RELEASE_GATE.json',gate)
        update(stage='CPU_INPUT_GATE_PASSED', cpu_gate=gate)
        build = read(CONSUMERS/'BUILD.json')
        for index, arm in enumerate(('baseline_observer','mass_delta_only')):
            assert time.monotonic()+(6.2 if index==0 else 3.1)*3600 < deadline, 'Insufficient bounded handoff time'
            with api.build_kaggle_client() as client:
                quota = client.kernels.kernels_api_client.get_accelerator_quota_statistics(ApiGetAcceleratorQuotaStatisticsRequest()).gpu_quota
            hours = (quota.total_time_allowed-quota.time_used-quota.time_reserved).total_seconds()/3600
            assert hours >= (6.2 if index == 0 else 3.1), 'Insufficient remaining quota'
            info = build['launches'][arm]
            ref = info['ref']
            launch = CONSUMERS/'launch'/arm
            assert sha(launch/'kernel.py') == info['kernel_sha256']
            assert sha(launch/'kernel-metadata.json') == info['metadata_sha256']
            meta = read(launch/'kernel-metadata.json')
            assert meta['id']==ref and meta['is_private'] and meta['enable_gpu'] and not meta['enable_internet']
            existing = api.kernels_list(mine=True, search=meta['title'])
            assert existing == [], 'Remote identity exists; manual reconciliation required'
            receipt_path = CONSUMERS/('launch_'+arm+'.json')
            assert not receipt_path.exists(), 'Existing push intent; manual reconciliation required'
            receipt = dict(utc=now(), status='PUSH_INTENT',ref=ref, kernel_sha256=info['kernel_sha256'],
                           manifest_sha256=build['manifest_sha256'],quota_before_hours=hours,private=True,submission=False)
            save(receipt_path,receipt)
            update(stage='LAUNCHING_'+arm.upper())
            result = api.kernels_push(str(launch), timeout='11100')
            response = result.to_dict() if result else None
            receipt.update(status='PUSH_RESPONSE_RECORDED',response=response,accepted_utc=now())
            save(receipt_path,receipt)
            assert response and not response.get('error') and response.get('versionNumber') == 1
            assert response.get('ref')=='/code/'+ref
            for field in ('invalidDatasetSources','invalidCompetitionSources','invalidKernelSources'):
                assert not response.get(field), field
            state['gpu_launches'] += 1
            update(stage='WAITING_'+arm.upper())
            wait(ref)
            folder = CONSUMERS/'output_v1'/arm
            done = read(fetch(api,ref,1,folder,'r68_complete.json'))
            for name,digest in done['files'].items():
                fetch(api,ref,1,folder,name,digest)
            technical = validate_consumer(folder,arm,build)
            save(folder/'OUTPUT_FREEZE.json',technical)
            receipt.update(status='COMPLETE_HASH_FROZEN_TECHNICAL_PASS',finished_utc=now(),
                           complete_sha256=technical['complete_sha256'])
            save(receipt_path,receipt)
            update(stage='COMPLETE_'+arm.upper(),last_complete=technical)
        update(status='BOTH_ARMS_COMPLETE_FROZEN_AWAITING_BLIND_EVALUATION',stage='DONE',gpu_jobs=0)
    except BaseException as error:
        update(status='STOPPED_RECONCILE_BEFORE_ANY_RETRY',error_type=type(error).__name__,error=str(error))
        raise
    finally:
        # Keep the durable lock/intent to prevent automatic duplicate coordinators.
        save(HERE/'handoff_v2_exit.json',dict(utc=now(),pid=os.getpid(),status=state['status']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config-sha256', required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    main(args.config_sha256)
