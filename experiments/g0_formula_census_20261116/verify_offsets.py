"""Verify all selected offsets and price complete SMILES access; no SMILES read."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import hashlib,json,sys,time,ctypes
from pathlib import Path
CPU0,WALL0=time.process_time(),time.monotonic()
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'msn_supervision_20261116'))
import census as common
ROW_DTYPE=np.dtype([('source_row','<u4'),('formula_id','<u4'),('status','u1'),('dictionary_flag','u1'),('reason','u1')])
OUT_DTYPE=np.dtype(ROW_DTYPE.descr+[('smiles_start','<u8'),('smiles_stop','<u8')])
GAPS=(0,256,1024,4096,16384);MAX_REQUEST=4<<20;BLOB_BYTES=5520120062
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def load(path):return json.loads(Path(path).read_text())
def save(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
def memory():
    m=common.Mem();m.cb=ctypes.sizeof(m);assert common.meminfo(common.handle,ctypes.byref(m),m.cb)
    assert m.peak_ws<1_800_000_000
    return m.peak_ws
def costs(starts,stops,gap):
    previous_start=None;previous_stop=None;total=0;n=0;requests=0;largest=0
    def finish(lo,hi):return hi-lo,1,(hi-lo+MAX_REQUEST-1)//MAX_REQUEST,hi-lo
    for lo,hi in zip(starts,stops):
        lo=int(lo)+128;hi=int(hi)+128
        assert lo<=hi
        if lo==hi:continue
        if previous_start is None:previous_start,previous_stop=lo,hi
        elif lo-previous_stop<=gap:previous_stop=max(hi,previous_stop)
        else:
            b,k,q,m=finish(previous_start,previous_stop);total+=b;n+=k;requests+=q;largest=max(largest,m)
            previous_start,previous_stop=lo,hi
    if previous_start is not None:
        b,k,q,m=finish(previous_start,previous_stop);total+=b;n+=k;requests+=q;largest=max(largest,m)
    return {'gap_bytes':gap,'payload_bytes':total,'coalesced_intervals':n,'http_requests_4MiB':requests,
            'charged_bytes_with_sentinels':total+requests,'largest_interval_bytes':largest}

def main():
    plan_path=HERE/'data/PHASE3A_PLAN.json';plan=load(plan_path)
    rec_path=HERE/'data/PHASE3A_DOWNLOAD.json';rec=load(rec_path)
    assert rec['status']=='COMPLETE_SELECTED_OFFSETS_ONLY'
    assert rec['plan_sha256']==sha(plan_path)
    assert rec['output_path']=='data/selected_offsets.bin' and rec['file_bytes']==plan['expected_output_bytes']==37679496
    assert rec['phase_received_body_bytes']>=749107885
    assert rec['phase_charged_body_bytes']==749114602
    path=HERE/rec['output_path'];assert path.stat().st_size==37679496 and sha(path)==rec['observed_sha256']
    source=HERE/'data/selected_rows.bin';row=load(HERE/'ROW_CENSUS.json')
    assert sha(source)==plan['selected_rows_sha256']==row['selected_rows_sha256']
    assert plan['source_file']=='casmi26-pubchem-tier/pc_off.npy' and plan['source_total_bytes']==847004048
    assert plan['source_data_offset']==128 and plan['dtype']=='<i8' and plan['source_shape']==[105875490]
    assert len(plan['intervals'])==6269
    prior=float(rec['resources']['total_phase_cpu_seconds'])
    assert prior>=46.28125
    assert not (HERE/'data/OFFSET_VERIFY_FREEZE.json').exists()
    freeze={'phase':'before_offset_values','code_sha256':sha(__file__),
            'protocol_sha256':sha(HERE/'PHASE3A_PROTOCOL.txt'),'plan_sha256':sha(plan_path),
            'download_receipt_sha256':sha(rec_path),'source_rows_sha256':sha(source),
            'offset_body_sha256':rec['observed_sha256'],'prior_phase_cpu_seconds':prior}
    save(HERE/'data/OFFSET_VERIFY_FREEZE.json',freeze)
    rows=np.memmap(source,dtype=ROW_DTYPE,mode='r',shape=(257924,))
    offsets=np.memmap(path,dtype='<i8',mode='r',shape=(37679496//8,))
    starts=[];stops=[];destinations=[];expected_dest=0;last_offset=None;observed=0
    for interval in plan['intervals']:
        lo,hi=interval['start'],interval['stop'];dl,dh=interval['destination_start'],interval['destination_stop']
        assert 128<=lo<hi<=847004048 and (lo-128)%8==0 and (hi-lo)%8==0
        assert dl==expected_dest and dh-dl==hi-lo and dl%8==0 and dh%8==0
        if starts:assert lo>=stops[-1]
        values=offsets[dl//8:dh//8]
        assert len(values)>0 and int(values[0])>=0 and int(values[-1])<=BLOB_BYTES
        assert (np.diff(values)>=0).all()
        if last_offset is not None:assert int(values[0])>=last_offset
        last_offset=int(values[-1]);observed+=len(values);expected_dest=dh
        starts.append(lo);stops.append(hi);destinations.append(dl)
    assert expected_dest==37679496
    starts=np.asarray(starts,dtype=np.int64);stops=np.asarray(stops,dtype=np.int64)
    destinations=np.asarray(destinations,dtype=np.int64)
    positions=128+8*np.asarray(rows['source_row'],dtype=np.int64)
    which=np.searchsorted(starts,positions,side='right')-1
    assert (which>=0).all() and (positions+16<=stops[which]).all()
    local_bytes=destinations[which]+positions-starts[which]
    assert (local_bytes%8==0).all()
    lo=np.asarray(offsets[local_bytes//8],dtype=np.int64)
    hi=np.asarray(offsets[local_bytes//8+1],dtype=np.int64)
    assert (lo>=0).all() and (lo<=hi).all() and (hi<=BLOB_BYTES).all()
    assert (lo[1:]>=hi[:-1]).all()
    out=np.empty(len(rows),dtype=OUT_DTYPE)
    for field in ROW_DTYPE.names:out[field]=rows[field]
    out['smiles_start']=lo;out['smiles_stop']=hi
    outpath=HERE/'data/selected_smiles_ranges.npy';np.save(outpath,out,allow_pickle=False)
    lengths=hi-lo;remaining=1000000000-rec['phase_charged_body_bytes']
    curve=[]
    assert costs([0,8,50],[8,16,50],0)['payload_bytes']==16
    assert costs([0,8,50],[8,16,50],0)['coalesced_intervals']==1
    for gap in GAPS:
        value=costs(lo,hi,gap);value['remaining_budget_after_estimated_transfer']=remaining-value['charged_bytes_with_sentinels']
        value['fits_current_transfer_budget']=value['charged_bytes_with_sentinels']<=remaining
        curve.append(value)
    assert curve[0]['payload_bytes']==int(lengths.sum())
    cpu=time.process_time()-CPU0;peak=memory();assert prior+cpu+5<1200
    assert sha(__file__)==freeze['code_sha256'] and sha(HERE/'PHASE3A_PROTOCOL.txt')==freeze['protocol_sha256']
    result={'status':'COMPLETE_ALL_SELECTED_OFFSETS_VERIFIED_NO_SMILES_READ','selected_rows':len(rows),
            'selected_rows_with_unknown_index_status':int(np.count_nonzero(rows['status']!=0)),
            'offsets_observed_with_overread':observed,'selected_offset_pairs_reconstructed':len(lo),
            'source_smiles_empty_rows':int(np.count_nonzero(lengths==0)),
            'smiles_byte_lengths':{'minimum':int(lengths.min()),'maximum':int(lengths.max()),
                                  'mean':float(lengths.mean()),'sum':int(lengths.sum())},
            'smiles_transfer_curve':curve,'operating_smiles_gap_selected':None,'smiles_downloads':0,
            'source_smiles_decoded':0,'selected_smiles_ranges_sha256':sha(outpath),
            'selected_smiles_ranges_file_bytes':outpath.stat().st_size,
            'offset_download_receipt_sha256':sha(rec_path),'freeze_sha256':sha(HERE/'data/OFFSET_VERIFY_FREEZE.json'),
            'phase_received_body_bytes':rec['phase_received_body_bytes'],'phase_charged_body_bytes':rec['phase_charged_body_bytes'],
            'remaining_transfer_budget_bytes':remaining,'G0_passed':False,'T_Bstar_status':'UNKNOWN',
            'resources':{'prior_phase_cpu_seconds':prior,'verifier_cpu_seconds':cpu,
                         'measured_phase_cpu_seconds':prior+cpu,'unmeasured_cpu_reserve_seconds':5.,
                         'wall_seconds':time.monotonic()-WALL0,'peak_working_set_bytes':peak,'cpu_cores':1,'gpu_hours':0,'cloud_usd':0}}
    save(HERE/'OFFSETS_VERIFIED.json',result);print(json.dumps(result))

if __name__=='__main__':main()
