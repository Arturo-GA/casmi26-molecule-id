"""Engineering-only offset coalescence costs; no offset values or source bytes."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import ctypes,hashlib,json,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'msn_supervision_20261116'))
import census as common
CPU0=time.process_time()
GAPS=(0,256,1024,4096,16384);CHUNK=4*1024**2
DTYPE=np.dtype([('source_row','<u4'),('formula_id','<u4'),('status','u1'),('dictionary_flag','u1'),('reason','u1')],align=False)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def new_state():return {'start':None,'stop':None,'bytes':0,'intervals':0,'requests':0,'max_interval_bytes':0}
def flush(s):
    if s['start'] is None:return
    size=s['stop']-s['start'];s['bytes']+=size;s['intervals']+=1
    s['requests']+=(size+CHUNK-1)//CHUNK;s['max_interval_bytes']=max(s['max_interval_bytes'],size)
    s['start']=None;s['stop']=None
def add(s,lo,hi,gap):
    if s['start'] is None:s['start'],s['stop']=lo,hi
    elif lo-s['stop']<=gap:s['stop']=max(s['stop'],hi)
    else:flush(s);s['start'],s['stop']=lo,hi

def main():
    summary=json.loads((HERE/'ROW_CENSUS.json').read_text())
    assert summary['status']=='COMPLETE_INDEX_RELATIVE_ROW_CENSUS_NO_IDENTITY_DECISION'
    path=HERE/'data/selected_rows.bin';assert sha(path)==summary['selected_rows_sha256']
    assert path.stat().st_size==summary['selected_possible_rows']*DTYPE.itemsize
    test=new_state()
    for lo,hi in ((128,144),(144,160),(168,192),(8000128,8000144)):add(test,lo,hi,0)
    flush(test);assert test['bytes']==72 and test['intervals']==3
    n=summary['selected_possible_rows'];a=np.memmap(path,mode='r',dtype=DTYPE,shape=(n,)) if n else None
    states={gap:new_state() for gap in GAPS};run_start=None;last=None;nruns=0;seen=0
    def emit(first,end):
        for gap,s in states.items():add(s,128+8*first,128+8*(end+2),gap)
    for start in range(0,n,65536):
        rows=np.asarray(a[start:min(start+65536,n)]['source_row'],dtype=np.int64)
        assert len(rows) and (np.diff(rows)>0).all() and (last is None or rows[0]>last)
        boundaries=np.flatnonzero(np.diff(rows)!=1)+1
        for block in np.split(rows,boundaries):
            first,end=int(block[0]),int(block[-1])
            if last is not None and first==last+1:last=end
            else:
                if run_start is not None:emit(run_start,last);nruns+=1
                run_start,last=first,end
        seen+=len(rows)
        m=common.Mem();m.cb=ctypes.sizeof(m);assert common.meminfo(common.handle,ctypes.byref(m),m.cb)
        assert m.peak_ws<1_800_000_000
        assert summary['resources']['measured_phase_cpu_seconds']+time.process_time()-CPU0+5<1200
    if run_start is not None:emit(run_start,last);nruns+=1
    for s in states.values():flush(s)
    assert seen==n and nruns==summary['selected_consecutive_runs']
    minimum=8*(n+nruns);assert states[0]['bytes']==minimum
    curve=[]
    for gap,s in states.items():
        curve.append({'gap_bytes':gap,'offset_payload_bytes':s['bytes'],'coalesced_intervals':s['intervals'],
                      'http_requests_4MiB':s['requests'],'charged_bytes_with_sentinels':s['bytes']+s['requests'],
                      'additional_offset_bytes_over_minimum':s['bytes']-minimum,
                      'largest_coalesced_interval_bytes':s['max_interval_bytes'],
                      'remaining_after_offset_estimate':summary['remaining_transfer_budget_bytes']-s['bytes']-s['requests']})
    result={'status':'COST_CURVE_ONLY_NO_OFFSET_READ','selected_rows':n,'selected_runs':nruns,
            'unique_offset_entries':n+nruns,'minimum_offset_payload_bytes':minimum,'curve':curve,
            'operating_gap_selected':None,'source_array_values_read':False,'downloads_new':0,
            'public_range_coordinates':False,'selected_rows_sha256':summary['selected_rows_sha256'],
            'row_census_sha256':sha(HERE/'ROW_CENSUS.json'),'code_sha256':sha(__file__),
            'protocol_sha256':sha(HERE/'OFFSET_COST_PROTOCOL.txt'),
            'cpu_seconds':time.process_time()-CPU0,
            'measured_phase_cpu_seconds':summary['resources']['measured_phase_cpu_seconds']+time.process_time()-CPU0,
            'unmeasured_cpu_reserve_seconds':5.}
    (HERE/'OFFSET_COST_CURVE.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
