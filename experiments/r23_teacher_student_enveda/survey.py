"""Custodian-only aggregate survey, no query selection or individual answers printed."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[name]='1'
import collections,ctypes,hashlib,json,time
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1)
ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p;ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t];assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def walk(x,keys,scaf):
    if isinstance(x,list):
        for v in x:walk(v,keys,scaf)
    elif isinstance(x,dict):
        for k in ('key','metric_key','inchikey14'):
            if isinstance(x.get(k),str):keys.add(x[k])
        if isinstance(x.get('scaffold'),str):scaf.add(x['scaffold'])
        for v in x.values():
            if isinstance(v,(dict,list)):walk(v,keys,scaf)
def main():
    t=time.monotonic();r19=ROOT/'experiments/r19_mixed_blind200';s=read(r19/'survey.json');assert sha(r19/'sealed/reservoir.json')==s['reservoir_sha256'];keys=set();scaf=set();pins={}
    paths=[ROOT/p for p in s['exclusion_pins']]+[r19/f'sealed/{split}_answers.json' for split in ('development','confirmation')]+[ROOT/'experiments/r20_individual_blind200/sealed/answer_key.json',ROOT/'experiments/r21_signal_confirmation_gpu_v2/sealed/all_labels.json',ROOT/'experiments/r22_selective_reranker_v2/upload/pretrain_labels.json']
    for p in paths:walk(read(p),keys,scaf);pins[str(p.relative_to(ROOT))]=sha(p)
    cat=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');props={r['key']:r for r in cat}
    pool=[r for r in read(r19/'sealed/reservoir.json') if r['key'] not in keys and r['source']=='enveda-180']
    neural=set(pq.read_table(ROOT/'experiments/r10_r8_confirmation_0479_gpu/cache/public_neural/molecules.parquet',columns=['key'],use_threads=False).column(0).to_pylist());msg=set(read(ROOT/'experiments/r10_r8_confirmation_0479_gpu/cache/msg_excluded_keys.json'))
    pretrained=neural|msg;eligible=[r for r in pool if r['key'] not in pretrained]
    report=dict(status='AGGREGATE_ONLY_NOT_SELECTED',enveda_new_to_own_panels_and_training=len(pool),in_public_neural_identity_table=sum(r['key'] in neural for r in pool),in_MSG=sum(r['key'] in msg for r in pool),outside_public_neural_and_MSG=len(eligible),outside_public_neural_MSG_and_old_scaffolds=sum(props[r['key']]['scaffold'] not in scaf for r in eligible),eligible_rare=sum(r['rare'] for r in eligible),eligible_views=dict(collections.Counter(str(len(r['views'])) for r in eligible)),known_prior_keys=len(keys),source='official enveda-180: reference spectra must be excluded from public baseline',exclusion_pins=pins,seconds=time.monotonic()-t)
    (HERE/'survey.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='exclusion_pins'},indent=2))
if __name__=='__main__':main()
