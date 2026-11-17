"""Private full-selection offset plan; never reads offset values."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import hashlib,json,sys,time
from pathlib import Path
CPU0=time.process_time()
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'msn_supervision_20261116'))
import census as common
DTYPE=np.dtype([('source_row','<u4'),('formula_id','<u4'),('status','u1'),('dictionary_flag','u1'),('reason','u1')])
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def load(path):return json.loads(Path(path).read_text())
def save(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')

def main():
    summary=load(HERE/'ROW_CENSUS.json');curve=load(HERE/'OFFSET_COST_CURVE.json')
    path=HERE/'data/selected_rows.bin';assert sha(path)==summary['selected_rows_sha256']==curve['selected_rows_sha256']
    assert summary['selected_possible_rows']==257924 and summary['selected_consecutive_runs']==13696
    assert summary['phase_charged_body_bytes']==711428837
    a=np.memmap(path,dtype=DTYPE,mode='r',shape=(257924,))
    rows=np.asarray(a['source_row'],dtype=np.int64)
    assert (np.diff(rows)>0).all() and rows.min()>=0 and rows.max()<105875489
    intervals=[];current=None
    for block in np.split(rows,np.flatnonzero(np.diff(rows)!=1)+1):
        lo,hi=128+8*int(block[0]),128+8*(int(block[-1])+2)
        if current is not None and lo-current[1]<=16384:current[1]=hi
        else:
            if current is not None:intervals.append(current)
            current=[lo,hi]
    if current is not None:intervals.append(current)
    assert len(intervals)==6269 and sum(hi-lo for lo,hi in intervals)==37679496
    out=[];dest=0
    for lo,hi in intervals:
        assert 128<=lo<hi<=847004048 and (lo-128)%8==0 and (hi-128)%8==0
        for start in range(lo,hi,4<<20):
            stop=min(start+(4<<20),hi);length=stop-start
            out.append({'start':start,'stop':stop,'destination_start':dest,'destination_stop':dest+length});dest+=length
    assert len(out)==6269 and dest==37679496
    prior=curve['measured_phase_cpu_seconds'];cpu=time.process_time()-CPU0
    plan={'dataset':'dmitriigluzdov/casmi26-pubchem-popularity-prior','version':13,
          'source_file':'casmi26-pubchem-tier/pc_off.npy','source_total_bytes':847004048,
          'dtype':'<i8','source_shape':[105875490],'source_data_offset':128,
          'intervals':out,'expected_output_bytes':dest,'destination':'data/selected_offsets.bin',
          'selected_rows':len(rows),'selected_rows_sha256':sha(path),'gap_bytes':16384,
          'max_request_bytes':4<<20,'expected_requests':6269,
          'inherited_phase_received_body_bytes':711428389,'inherited_phase_charged_body_bytes':711428837,
          'transfer_cap_bytes':1000000000,'prior_phase_cpu_seconds':prior,
          'plan_cpu_seconds':cpu,'measured_phase_cpu_seconds':prior+cpu,'unmeasured_cpu_reserve_seconds':5.,
          'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PHASE3A_PROTOCOL.txt'),
          'source_metadata_sha256':sha(HERE.parent/'g0_canonical_feasibility_20261116/PROBE.json'),
          'phase2_ledger_sha256':sha(HERE/'TRANSFER_LEDGER.json')}
    assert not (HERE/'data/PHASE3A_PLAN.json').exists()
    save(HERE/'data/PHASE3A_PLAN.json',plan)
    aggregate={'status':'PRIVATE_PLAN_FROZEN_NO_OFFSET_VALUES_READ','selected_rows':len(rows),
               'source_file_bytes':847004048,'gap_bytes':16384,'requests':len(out),'payload_bytes':dest,
               'charged_bytes':dest+len(out),'plan_sha256':sha(HERE/'data/PHASE3A_PLAN.json'),
               'code_sha256':plan['code_sha256'],'protocol_sha256':plan['protocol_sha256'],
               'plan_cpu_seconds':cpu,'measured_phase_cpu_seconds':prior+cpu,'unmeasured_cpu_reserve_seconds':5.,
               'remaining_transfer_budget_after_offset_reservation':1000000000-711428837-dest-len(out)}
    save(HERE/'PHASE3A_PLAN_SUMMARY.json',aggregate);print(json.dumps(aggregate))
if __name__=='__main__':main()
