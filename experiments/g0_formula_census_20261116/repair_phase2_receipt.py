"""Recover one completed cache receipt without a new request or value inspection."""
import hashlib,json,shutil,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
CPU0=time.process_time()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
def main():
    limits.MEMORY_LIMIT=int(1.8*1024**3);limits.resource_limits()
    progress=load(HERE/'PHASE2_PROGRESS.json');ledger=load(HERE/'TRANSFER_LEDGER.json')
    selection=load(HERE/'PHASE2_SELECTION.json');freeze=load(HERE/'PHASE2_DOWNLOAD_FREEZE.json')
    assert progress['status']=='STOPPED' and progress['arrays_completed']==0
    assert progress['cpu_seconds_process']==0.515625
    for name,expected in freeze['sources_sha256'].items():assert sha(HERE/name)==expected
    record=selection['parts'][0]['formula_ids'];target=(HERE/record['path']).resolve()
    assert target.is_relative_to((HERE/'data').resolve())
    request=ledger['requests'][-1];spec=record['source_spec']
    assert request['file']==spec['file'] and request['column']==spec['column']
    assert request['start']==spec['start'] and request['stop']==spec['stop']
    assert request['status']=='complete' and request['http_status']==206
    assert request['received_bytes']==record['bytes']==target.stat().st_size==2097152
    assert request['reserved_bytes']==record['bytes']+1
    assert sha(target)==request['sha256']=='cd0753edd039ed731ced038f26f36c419d17826ba55c10509ab4bfed7b58b931'
    assert request['content_range']==f"bytes {spec['start']}-{spec['stop']-1}/{spec['expected_total_bytes']}"
    receipt_path=(HERE/record['receipt_path']).resolve()
    assert receipt_path.is_relative_to((HERE/'data').resolve()) and not receipt_path.exists()
    history=HERE/'attempts/phase2_attempt01';history.mkdir(parents=True,exist_ok=False)
    names=('download_ids_status.py','PHASE2_SELECTION.json','PHASE2_DOWNLOAD_FREEZE.json','PHASE2_PROGRESS.json','TRANSFER_LEDGER.json')
    for name in names:shutil.copyfile(HERE/name,history/name)
    receipt_path.parent.mkdir(parents=True,exist_ok=True)
    receipt={'dataset':ledger['dataset'],'version':ledger['version'],'ranges':[spec],
        'output_path':str(target.relative_to(HERE)),'file_bytes':record['bytes'],'observed_sha256':request['sha256'],
        'published_range_sha256':None,'full_container_hash_verified':False,
        'integrity_scope':'Reconstructed sidecar: local complete array SHA256 matches the exact206 request in preserved ledger; no full-container verification.',
        'plan_sha256':ledger['plan_sha256'],'objects':ledger['objects'],'request_indices':[len(ledger['requests'])-1],
        'transfer_ledger_sha256':sha(HERE/'TRANSFER_LEDGER.json'),
        'phase_received_body_bytes':ledger['received_body_bytes'],'phase_charged_body_bytes':ledger['charged_body_bytes'],
        'code_sha256':freeze['sources_sha256']['remote_reader.py'],'protocol_sha256':freeze['sources_sha256']['PROTOCOL.txt'],
        'resources':{'original_request_cpu_seconds':None,'original_request_peak_memory_bytes':None},
        'target_rows_read':0,'fingerprint_payload_read':False,'reconstructed_from_ledger':True,'reconstructed_utc':limits.utc()}
    save(receipt_path,receipt)
    result={'status':'RECOVERED_COMPLETE_ARRAY_RECEIPT_NO_NETWORK','failed_attempt_cpu_seconds':progress['cpu_seconds_process'],
        'repair_cpu_seconds':time.process_time()-CPU0,'request_index':len(ledger['requests'])-1,'recovered_array_sha256':request['sha256'],
        'recovered_receipt_path':record['receipt_path'],'recovered_receipt_sha256':sha(receipt_path),
        'prior_attempt_files_sha256':{name:sha(history/name) for name in names},
        'source_spec':spec,'dataset_body_bytes_received':0,'ledger_changed':False,
        'amendment_sha256':sha(HERE/'TECHNICAL_REPAIR_01.txt'),'code_sha256':sha(__file__)}
    assert sha(HERE/'TRANSFER_LEDGER.json')==result['prior_attempt_files_sha256']['TRANSFER_LEDGER.json']
    save(HERE/'PHASE2_REPAIR.json',result)
    print(json.dumps({k:result[k] for k in ('status','failed_attempt_cpu_seconds','repair_cpu_seconds','dataset_body_bytes_received')}))
if __name__=='__main__':main()
