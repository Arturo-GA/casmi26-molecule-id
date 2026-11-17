"""Phase2 annotation-only driver; never reads targets, formulas or fingerprints."""
import json,sys,time
from pathlib import Path
import remote_reader as remote

HERE=Path(__file__).resolve().parent;CPU0=time.process_time();WALL0=time.monotonic()
UNMEASURED_RESERVE=5.0

class PhaseReader(remote.RemoteReader):
    def __init__(self,previous_cpu):
        self.previous_cpu=previous_cpu
        super().__init__(('formula_ids','status'))
    def guard(self):
        super().guard()
        assert self.previous_cpu+time.process_time()-CPU0+UNMEASURED_RESERVE<1200,'Cumulative phase CPU cap'

def specification(record,plan):
    return {'file':record['container'],'start':record['byte_start'],'stop':record['byte_end_exclusive'],
            'column':record['column'],'expected_total_bytes':plan['containers'][record['container']]['bytes']}

def make_selection(plan):
    by_start={}
    for record in plan['ranges']:
        if record['column'] in ('formula_ids','status'):
            by_start.setdefault(record['source_row_start'],{})[record['column']]=record
    parts=[];row=0;total=0
    for index,(start,records) in enumerate(sorted(by_start.items())):
        assert start==row and set(records)=={'formula_ids','status'}
        count=records['formula_ids']['shape'][0]
        assert count>0 and records['status']['shape']==[count]
        part={'part':index,'start':start,'rows':count}
        for column,itemsize in (('formula_ids',4),('status',1)):
            record=records[column];assert record['bytes']==count*itemsize
            spec=specification(record,plan);remote.validate_spec(spec,plan,('formula_ids','status'))
            part[column]={'path':f'data/parts/part{index:03d}.{column}.bin','bytes':record['bytes'],
                          'receipt_path':f'data/receipts/part{index:03d}.{column}.json','source_spec':spec}
            total+=record['bytes']
        parts.append(part);row+=count
    assert len(parts)==202 and row==105875489 and total==529377445
    return {'rows':row,'parts':parts,'array_count':404,'new_payload_bytes':total}

def main():
    remote.limits.MEMORY_LIMIT=int(1.8*1024**3);resource_limits=remote.limits.resource_limits()
    census=json.loads((HERE/'DICTIONARY_CENSUS.json').read_text())
    assert census['status']=='DICTIONARY_CENSUS_ONLY_NO_MEMBERSHIP_DECISION'
    assert not census['IDs_status_read'] and not census['pubchem_smiles_read']
    previous=census['resources']['phase_cpu_seconds'];assert previous==23.484375
    repair_path=HERE/'PHASE2_REPAIR.json'
    repair=json.loads(repair_path.read_text()) if repair_path.exists() else None
    failed_cpu=repair['failed_attempt_cpu_seconds'] if repair else 0.
    repair_cpu=repair['repair_cpu_seconds'] if repair else 0.
    cumulative_previous=previous+failed_cpu+repair_cpu
    if repair:assert repair['status']=='RECOVERED_COMPLETE_ARRAY_RECEIPT_NO_NETWORK' and failed_cpu==0.515625
    dictionary=json.loads((HERE/'DICTIONARY_DOWNLOAD.json').read_text())
    assert remote.sha_file(HERE/'remote_reader.py')==dictionary['code_sha256'],'Frozen reader changed'
    assert remote.sha_file(HERE/'PROTOCOL.txt')==dictionary['protocol_sha256'],'Phase1 protocol changed'
    assert (HERE/'PHASE2_PROTOCOL.txt').is_file()
    plan=json.loads(remote.PLAN.read_text());selection=make_selection(plan)
    selection_path=HERE/'PHASE2_SELECTION.json'
    if selection_path.exists():
        assert repair and remote.sha_file(selection_path)==repair['prior_attempt_files_sha256']['PHASE2_SELECTION.json']
        assert json.loads(selection_path.read_text())==selection,'Resume selection differs'
        assert remote.sha_file(HERE/'PHASE2_DOWNLOAD_FREEZE.json')==repair['prior_attempt_files_sha256']['PHASE2_DOWNLOAD_FREEZE.json']
    else:remote.write_json(selection_path,selection)
    tracked=('PHASE2_PROTOCOL.txt','PROTOCOL.txt','remote_reader.py','download_ids_status.py','row_census.py','DICTIONARY_CENSUS.json','PHASE2_SELECTION.json')
    if repair:tracked+=('PHASE2_REPAIR.json','TECHNICAL_REPAIR_01.txt')
    freeze={'sources_sha256':{name:remote.sha_file(HERE/name) for name in tracked},'plan_sha256':remote.sha_file(remote.PLAN),
            'dataset':remote.DATASET,'version':13,'allowed_columns':['formula_ids','status'],'prior_phase_cpu_seconds':previous,
            'unmeasured_cpu_safety_reserve_seconds':UNMEASURED_RESERVE,'phase_cpu_cap_seconds':1200,'phase_body_cap_bytes':remote.BUDGET,
            'new_payload_bytes':selection['new_payload_bytes'],'stage':'before_resume_after_receipt_repair' if repair else 'before_first_phase2_annotation_request',
            'failed_attempt_cpu_seconds':failed_cpu,'repair_cpu_seconds':repair_cpu,
            'previous_download_freeze_sha256':repair['prior_attempt_files_sha256']['PHASE2_DOWNLOAD_FREEZE.json'] if repair else None}
    remote.write_json(HERE/'PHASE2_DOWNLOAD_FREEZE.json',freeze)
    progress={'status':'started','arrays_completed':0,'array_count':404,'target_rows_read':0,'fingerprint_payload_read':False}
    remote.write_json(HERE/'PHASE2_PROGRESS.json',progress)
    try:
        (HERE/'data/receipts').mkdir(parents=True,exist_ok=True)
        with PhaseReader(cumulative_previous) as reader:
            assert reader.ledger['charged_body_bytes']>=dictionary['phase_charged_body_bytes']
            # One chunk per annotation array: each array is <=2MiB. Reserve404
            # sentinel bytes in addition to the exact payload before starting.
            assert all(part[name]['bytes']<=remote.CHUNK for part in selection['parts'] for name in ('formula_ids','status'))
            assert reader.ledger['charged_body_bytes']+selection['new_payload_bytes']+404<=remote.BUDGET
            initial_received=dictionary['phase_received_body_bytes'];initial_charged=dictionary['phase_charged_body_bytes']
            for part in selection['parts']:
                for column in ('formula_ids','status'):
                    reader.guard();record=part[column]
                    receipt=reader.read_ranges([record['source_spec']],record['path'],record['receipt_path'],record['bytes'])
                    assert receipt['file_bytes']==record['bytes'] and not receipt['full_container_hash_verified']
                    record['sha256']=receipt['observed_sha256'];record['receipt_sha256']=remote.sha_file(HERE/record['receipt_path'])
                    record['version']=receipt['version'];record['object_identity']=receipt['objects'][record['source_spec']['file']]
                    progress['arrays_completed']+=1
                    progress.update(status='downloading',phase_received_body_bytes=reader.ledger['received_body_bytes'],
                                    phase_charged_body_bytes=reader.ledger['charged_body_bytes'],
                                    cpu_seconds_process=time.process_time()-CPU0)
                    remote.write_json(HERE/'PHASE2_PROGRESS.json',progress)
                if (part['part']+1)%20==0:
                    print(json.dumps({'parts_completed':part['part']+1,'arrays_completed':progress['arrays_completed'],
                                      'new_received_body_bytes':reader.ledger['received_body_bytes']-initial_received}),flush=True)
            reader.guard()
            for name,expected in freeze['sources_sha256'].items():assert remote.sha_file(HERE/name)==expected,'Frozen source changed during transfer'
            remote.write_json(HERE/'PHASE2_LAYOUT.json',selection)
            receipt={'status':'COMPLETE_ANNOTATION_DOWNLOAD_ONLY','dataset':remote.DATASET,'version':13,'arrays_completed':404,
                'rows':selection['rows'],'new_payload_bytes':selection['new_payload_bytes'],
                'new_received_body_bytes':reader.ledger['received_body_bytes']-initial_received,
                'new_charged_body_bytes':reader.ledger['charged_body_bytes']-initial_charged,
                'phase_received_body_bytes':reader.ledger['received_body_bytes'],'phase_charged_body_bytes':reader.ledger['charged_body_bytes'],
                'layout_sha256':remote.sha_file(HERE/'PHASE2_LAYOUT.json'),'freeze_sha256':remote.sha_file(HERE/'PHASE2_DOWNLOAD_FREEZE.json'),
                'transfer_ledger_sha256':remote.sha_file(HERE/'TRANSFER_LEDGER.json'),
                'resources':{'cpu_seconds_process':time.process_time()-CPU0,'prior_phase_cpu_seconds':previous,
                    'failed_attempt_cpu_seconds':failed_cpu,'repair_cpu_seconds':repair_cpu,
                    'total_phase_cpu_seconds':cumulative_previous+time.process_time()-CPU0,'unmeasured_cpu_safety_reserve_seconds':UNMEASURED_RESERVE,
                    'wall_seconds_process':time.monotonic()-WALL0,**remote.limits.memory(),**resource_limits},
                'target_rows_read':0,'fingerprint_payload_read':False,'pubchem_smiles_read':False,
                'full_container_hash_verified':False,'source_membership_evaluated':False,'g0_passed':False}
            remote.write_json(HERE/'PHASE2_DOWNLOAD.json',receipt)
            progress['status']='complete';remote.write_json(HERE/'PHASE2_PROGRESS.json',progress)
        print(json.dumps({key:receipt[key] for key in ('status','arrays_completed','new_received_body_bytes','phase_received_body_bytes','phase_charged_body_bytes','resources')}),flush=True)
    except Exception as error:
        progress.update(status='STOPPED',error_type=type(error).__name__,cpu_seconds_process=time.process_time()-CPU0,
                        total_phase_cpu_seconds=cumulative_previous+time.process_time()-CPU0)
        remote.write_json(HERE/'PHASE2_PROGRESS.json',progress)
        raise RuntimeError('Phase2 transfer stopped; caches and sanitized progress preserved') from None

if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps({'status':'STOPPED','error_type':type(error).__name__,'detail':'See sanitized phase2 progress; no URL printed.'}),flush=True)
        raise SystemExit(1)
