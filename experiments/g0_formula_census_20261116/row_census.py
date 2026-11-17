"""Complete index-relative row selection; no targets, spectra, offsets or SMILES."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import collections as C
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SOURCE=HERE.parent/'g0_canonical_feasibility_20261116'
sys.path.insert(0,str(HERE.parent/'msn_supervision_20261116'))
import census as common
import numpy as np
CPU0,WALL0=time.process_time(),time.monotonic()
N=105875489;DICT_N=2844546;PREVIOUS_CPU=23.484375;RESERVE_CPU=5.
DTYPE=np.dtype([('source_row','<u4'),('formula_id','<u4'),('status','u1'),('dictionary_flag','u1'),('reason','u1')],align=False)
assert DTYPE.itemsize==11

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def child(path):
    p=(HERE/path).resolve();assert p.is_relative_to((HERE/'data').resolve());return p
def guard(prior_cpu):
    m=common.Mem();m.cb=ctypes.sizeof(m);assert common.meminfo(common.handle,ctypes.byref(m),m.cb)
    assert m.peak_ws<1_800_000_000
    assert prior_cpu+time.process_time()-CPU0+RESERVE_CPU<1190
    return m.peak_ws

def select(ids,status,flags):
    valid=ids<len(flags)
    mapped=np.zeros(len(ids),dtype=np.uint8);mapped[valid]=flags[ids[valid]]
    reason=np.zeros(len(ids),dtype=np.uint8)
    reason[(mapped&1)!=0]|=1
    reason[(mapped&254)!=0]|=2
    reason[status!=0]|=4
    reason[~valid]|=8
    reason[status>1]|=16
    return mapped,reason,valid

def checks():
    f=np.asarray([0,1,2],dtype=np.uint8)
    ids=np.asarray([0,1,2,0,9,0],dtype=np.uint32)
    status=np.asarray([0,0,0,1,0,2],dtype=np.uint8)
    mapped,reason,valid=select(ids,status,f)
    assert reason.tolist()==[0,1,2,4,8,20]
    assert np.flatnonzero(reason).tolist()==[1,2,3,4,5]
    assert mapped.tolist()==[0,1,2,0,0,0] and not valid[4]
    return {'union_retains_all_unknown_status_oor':True,'oor_never_indexes_dictionary':True,'one_row_per_union':True}

def main():
    summary1=load(HERE/'DICTIONARY_CENSUS.json');download=load(HERE/'PHASE2_DOWNLOAD.json')
    layout=load(HERE/'PHASE2_LAYOUT.json');full_index=load(SOURCE/'data/INDEX.json');index=full_index['collections']['pubchem']
    assert summary1['resources']['phase_cpu_seconds']==PREVIOUS_CPU
    assert download['version']==13 and download['arrays_completed']==404
    assert download['layout_sha256']==sha(HERE/'PHASE2_LAYOUT.json')
    assert download['phase_charged_body_bytes']<=1_000_000_000
    prior_cpu=float(download['resources']['total_phase_cpu_seconds'])
    assert download['resources']['prior_phase_cpu_seconds']==PREVIOUS_CPU and prior_cpu>=PREVIOUS_CPU
    assert layout['rows']==N and len(layout['parts'])==len(index['parts'])==202
    flags_path=HERE/'data/dictionary_flags.npy';assert sha(flags_path)==summary1['flags_sha256']
    flags=np.load(flags_path,mmap_mode='r',allow_pickle=False)
    assert flags.shape==(DICT_N,) and flags.dtype==np.uint8
    expected_start=0;byte_count=0
    for number,(part,spec) in enumerate(zip(layout['parts'],index['parts'])):
        assert part['part']==number and part['start']==spec['start']==expected_start
        assert part['rows']==spec['rows']>0;expected_start+=part['rows']
        for column,unit in (('formula_ids',4),('status',1)):
            record=part[column];path=child(record['path']);receipt=load(child(record['receipt_path']))
            source=spec['arrays'][column]
            size=part['rows']*unit;assert record['bytes']==size==path.stat().st_size
            expected_range={'file':source['file'],'start':source['offset'],'stop':source['offset']+size,
                            'column':column,'expected_total_bytes':full_index['containers'][source['file']]['bytes']}
            assert receipt['ranges']==[expected_range] and receipt['version']==13
            assert receipt['observed_sha256']==record['sha256'] and receipt['file_bytes']==size
            assert receipt['fingerprint_payload_read'] is False and receipt['target_rows_read']==0
            assert source['shape']==[part['rows']] and source['dtype']==('<u4' if unit==4 else '|u1')
            byte_count+=size
    assert expected_start==N and byte_count==529377445
    freeze={'phase':'before_ID_status_values','code_sha256':sha(__file__),
            'protocol_sha256':sha(HERE/'PHASE2_PROTOCOL.txt'),'index_sha256':sha(SOURCE/'data/INDEX.json'),
            'layout_sha256':sha(HERE/'PHASE2_LAYOUT.json'),'download_sha256':sha(HERE/'PHASE2_DOWNLOAD.json'),
            'dictionary_flags_sha256':summary1['flags_sha256'],'dictionary_census_sha256':sha(HERE/'DICTIONARY_CENSUS.json'),
            'prior_measured_cpu_seconds':prior_cpu,'unmeasured_cpu_reserve_seconds':RESERVE_CPU,'checks':checks()}
    assert not (HERE/'ROW_FREEZE.json').exists()
    save(HERE/'ROW_FREEZE.json',freeze)
    selected_path=HERE/'data/selected_rows.bin';assert not selected_path.exists()
    reason_counts=np.zeros(32,dtype=np.int64);status_counts=np.zeros(256,dtype=np.int64)
    flag_counts=np.zeros(256,dtype=np.int64);observed_possible_ids=np.zeros(DICT_N,dtype=np.uint8)
    coverage=[];total=0;selected=0;out_of_range=0;possible_runs=0;last_selected=None;current_run=0;max_run=0
    output_hash=hashlib.sha256();all_ids_hash=hashlib.sha256();all_status_hash=hashlib.sha256()
    with selected_path.open('xb') as out:
        for part in layout['parts']:
            ids=np.memmap(child(part['formula_ids']['path']),mode='r',dtype='<u4',shape=(part['rows'],))
            status=np.memmap(child(part['status']['path']),mode='r',dtype='u1',shape=(part['rows'],))
            idhash=hashlib.sha256();statushash=hashlib.sha256();part_selected=0;part_reasons=np.zeros(32,dtype=np.int64)
            for start in range(0,part['rows'],131072):
                stop=min(start+131072,part['rows']);i=np.asarray(ids[start:stop]);s=np.asarray(status[start:stop])
                ib=i.tobytes();sb=s.tobytes();idhash.update(ib);statushash.update(sb);all_ids_hash.update(ib);all_status_hash.update(sb)
                mapped,reason,valid=select(i,s,flags)
                selected_local=np.flatnonzero(reason);count=len(selected_local)
                observed_possible_ids[i[valid & (mapped!=0)]]=1
                out_of_range+=int((~valid).sum())
                rc=np.bincount(reason,minlength=32);reason_counts+=rc;part_reasons+=rc
                status_counts+=np.bincount(s,minlength=256)
                flag_counts+=np.bincount(mapped[valid],minlength=256)
                if count:
                    row_indices=part['start']+start+selected_local
                    assert last_selected is None or row_indices[0]>last_selected
                    record=np.empty(count,dtype=DTYPE)
                    record['source_row']=row_indices;record['formula_id']=i[selected_local]
                    record['status']=s[selected_local];record['dictionary_flag']=mapped[selected_local];record['reason']=reason[selected_local]
                    payload=record.tobytes();out.write(payload);output_hash.update(payload)
                    # Run lengths avoid fetching any offset values for the byte estimate.
                    gaps=np.flatnonzero(np.diff(row_indices)!=1)+1
                    runs=np.split(row_indices,gaps)
                    for run in runs:
                        if last_selected is not None and int(run[0])==last_selected+1:current_run+=len(run)
                        else:possible_runs+=1;current_run=len(run)
                        max_run=max(max_run,current_run);last_selected=int(run[-1])
                selected+=count;part_selected+=count;total+=len(i)
                guard(prior_cpu)
            assert idhash.hexdigest()==part['formula_ids']['sha256']
            assert statushash.hexdigest()==part['status']['sha256']
            coverage.append({'part':part['part'],'start':part['start'],'rows':part['rows'],'stop':part['start']+part['rows'],
                             'selected_rows':part_selected,'reason_histogram':{str(j):int(v) for j,v in enumerate(part_reasons) if v},
                             'formula_ids_sha256':idhash.hexdigest(),'status_sha256':statushash.hexdigest()})
            del ids,status
            if (part['part']+1)%25==0:print(json.dumps({'phase':'row_scan','parts':part['part']+1,'rows':total,'cpu_seconds':time.process_time()-CPU0}),flush=True)
    assert total==N==int(reason_counts.sum())==int(status_counts.sum())
    assert selected==N-int(reason_counts[0]) and selected_path.stat().st_size==selected*DTYPE.itemsize
    assert int(flag_counts.sum())+out_of_range==N
    assert sum(r['selected_rows'] for r in coverage)==selected
    save(HERE/'data/row_coverage.json',coverage)
    counts_by_reason={label:int(sum(reason_counts[r] for r in range(32) if r&bit))
                      for bit,label in ((1,'composition_match'),(2,'dictionary_unknown'),(4,'status_non_success'),(8,'formula_id_out_of_range'),(16,'status_unrecognized'))}
    measured=time.process_time()-CPU0
    result={'status':'COMPLETE_INDEX_RELATIVE_ROW_CENSUS_NO_IDENTITY_DECISION',
            'source_rows':N,'parts_examined':len(coverage),'source_arrays_verified':404,
            'selected_possible_rows':selected,'excluded_known_nonmatching_success_rows':int(reason_counts[0]),
            'counts_by_reason_overlapping':counts_by_reason,'reason_combination_histogram':{str(j):int(v) for j,v in enumerate(reason_counts) if v},
            'status_histogram':{str(j):int(v) for j,v in enumerate(status_counts) if v},
            'dictionary_flag_histogram_valid_ids':{str(j):int(v) for j,v in enumerate(flag_counts) if v},
            'possible_dictionary_ids_observed':int(observed_possible_ids.sum()),
            'selected_consecutive_runs':possible_runs,'longest_selected_run_rows':max_run,
            'unique_offset_entries_needed_exact':selected+possible_runs if selected else 0,
            'offset_value_bytes_minimum_without_transport_overhead':8*(selected+possible_runs),
            'selected_rows_file_bytes':selected_path.stat().st_size,'selected_rows_dtype':DTYPE.descr,
            'selected_rows_sha256':output_hash.hexdigest(),'coverage_sha256':sha(HERE/'data/row_coverage.json'),
            'raw_ids_concatenated_sha256':all_ids_hash.hexdigest(),'raw_status_concatenated_sha256':all_status_hash.hexdigest(),
            'freeze_sha256':sha(HERE/'ROW_FREEZE.json'),
            'phase_received_body_bytes':download['phase_received_body_bytes'],'phase_charged_body_bytes':download['phase_charged_body_bytes'],
            'remaining_transfer_budget_bytes':1_000_000_000-download['phase_charged_body_bytes'],
            'offsets_read':False,'source_smiles_read':False,'structure_membership_determined':False,
            'G0_passed':False,'T_Bstar_status':'UNKNOWN','trained_models_new':0,'scores_computed':0,
            'resources':{'curator_cpu_seconds':measured,'prior_phase_cpu_seconds':prior_cpu,
                         'measured_phase_cpu_seconds':prior_cpu+measured,'unmeasured_cpu_reserve_seconds':RESERVE_CPU,
                         'wall_seconds':time.monotonic()-WALL0,'peak_working_set_bytes':guard(prior_cpu),'cpu_cores':1,'gpu_hours':0,'cloud_usd':0},
            'interpretation':'Selection exhaustively covers this declared index only; pending exact original SMILES/metric and annotation-alignment closure.'}
    save(HERE/'ROW_CENSUS.json',result)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
