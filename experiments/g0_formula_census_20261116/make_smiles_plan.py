"""Plan all selected SMILES byte ranges from audited offsets; no text read."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import json
from pathlib import Path
import numpy as np
import remote_reader as remote

HERE=Path(__file__).resolve().parent;DATA=HERE/'data'
GAP=16384;MAX_REQUEST=4*1024**2

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def merge_and_chunk(starts,stops):
    merged=[];lo=None;hi=None
    for start,stop in zip(starts,stops):
        start=int(start)+128;stop=int(stop)+128
        assert 128<=start<stop<=5520120190
        if lo is None:lo,hi=start,stop
        elif start-hi<=GAP:hi=max(hi,stop)
        else:merged.append((lo,hi));lo,hi=start,stop
    if lo is not None:merged.append((lo,hi))
    intervals=[];destination=0
    for lo,hi in merged:
        for start in range(lo,hi,MAX_REQUEST):
            stop=min(start+MAX_REQUEST,hi);size=stop-start
            intervals.append(dict(start=start,stop=stop,destination_start=destination,destination_stop=destination+size))
            destination+=size
    return intervals,destination

def main():
    remote.limits.MEMORY_LIMIT=int(1.8*1024**3);limits=remote.limits.resource_limits()
    result=load(HERE/'OFFSETS_VERIFIED.json')
    assert result['status']=='COMPLETE_ALL_SELECTED_OFFSETS_VERIFIED_NO_SMILES_READ'
    assert result['selected_rows']==257924 and result['source_smiles_decoded']==0
    prior=result['resources']['measured_phase_cpu_seconds'];assert prior==58.265625
    curve=next(v for v in result['smiles_transfer_curve'] if v['gap_bytes']==GAP)
    assert curve['payload_bytes']==27598766 and curve['http_requests_4MiB']==10011
    source=DATA/'selected_smiles_ranges.npy'
    assert source.stat().st_size==result['selected_smiles_ranges_file_bytes']==6964204
    assert remote.sha_file(source)==result['selected_smiles_ranges_sha256']=='75479ef64602849de514289296eb0e12f3d7fe514b09d828b1250f0a99995841'
    assert (HERE/'PHASE3B_PROTOCOL.txt').exists()
    outpath=DATA/'PHASE3B_PLAN.json';assert not outpath.exists(),'Preserve prior plan'
    freeze={'before_selected_offset_values':True,'code_sha256':remote.sha_file(__file__),
            'protocol_sha256':remote.sha_file(HERE/'PHASE3B_PROTOCOL.txt'),
            'source_ranges_sha256':remote.sha_file(source),'offset_verification_sha256':remote.sha_file(HERE/'OFFSETS_VERIFIED.json')}
    freeze_path=DATA/'PHASE3B_PLAN_FREEZE.json';assert not freeze_path.exists()
    remote.write_json(freeze_path,freeze)
    rows=np.load(source,mmap_mode='r',allow_pickle=False)
    assert rows.shape==(257924,) and not rows.dtype.hasobject
    ids=rows['source_row'];starts=rows['smiles_start'];stops=rows['smiles_stop']
    assert (ids[1:]>ids[:-1]).all() and (starts<stops).all() and (starts[1:]>=stops[:-1]).all()
    assert int(stops[-1])<=5520120062
    assert int((stops-starts).sum())==12972198
    intervals,size=merge_and_chunk(starts,stops)
    assert len(intervals)==10011 and size==27598766
    # Independent coverage lookup: every complete selected byte span must be
    # contained in its fixed destination interval; no row is omitted.
    first=np.array([r['start'] for r in intervals],dtype=np.int64)
    last=np.array([r['stop'] for r in intervals],dtype=np.int64)
    indices=np.searchsorted(first,starts.astype(np.int64)+128,side='right')-1
    assert (indices>=0).all() and (stops+128<=last[indices]).all()
    plan={'dataset':remote.DATASET,'version':13,'source_file':'casmi26-pubchem-tier/pc_smiles.npy',
          'source_total_bytes':5520120190,'source_data_offset':128,'source_shape':[5520120062],'dtype':'|u1',
          'gap_bytes':GAP,'max_request_bytes':MAX_REQUEST,'selected_rows':257924,
          'selected_smiles_ranges_sha256':freeze['source_ranges_sha256'],'offset_verification_sha256':freeze['offset_verification_sha256'],
          'intervals':intervals,'expected_output_bytes':size,'selected_exact_text_bytes':12972198}
    remote.write_json(outpath,plan)
    assert remote.sha_file(__file__)==freeze['code_sha256']
    cpu=time.process_time()-CPU0;assert prior+cpu+5<1200
    summary={'status':'PRIVATE_SMILES_PLAN_FROZEN_NO_TEXT_READ','selected_rows':257924,'source_file_bytes':5520120190,
             'gap_bytes':GAP,'requests':len(intervals),'payload_bytes':size,'charged_bytes':size+len(intervals),
             'plan_sha256':remote.sha_file(outpath),'code_sha256':freeze['code_sha256'],'protocol_sha256':freeze['protocol_sha256'],
             'plan_cpu_seconds':cpu,'measured_phase_cpu_seconds':prior+cpu,'unmeasured_cpu_reserve_seconds':5.,
             'phase_charged_bytes_after_reservation':749114602+size+len(intervals),
             'remaining_transfer_budget_after_smiles_reservation':1_000_000_000-749114602-size-len(intervals),
             'smiles_values_read':False,'resources':{'wall_seconds':time.monotonic()-WALL0,**remote.limits.memory(),**limits}}
    remote.write_json(HERE/'PHASE3B_PLAN_SUMMARY.json',summary)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps({'status':'STOPPED','error_type':type(error).__name__,'text_read':False}),flush=True)
        raise SystemExit(1)
