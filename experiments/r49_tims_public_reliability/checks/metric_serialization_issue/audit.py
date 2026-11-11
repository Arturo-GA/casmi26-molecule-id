"""Reconstruct every aggregated vector and ranking, with separately implemented tie metrics."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r49_common import *
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def independent_metric(values,truth):
    if truth<0:return np.zeros(4)
    target=float(values[truth]);higher=sum(float(x)>target+1e-6 for x in values);ties=sum(abs(float(x)-target)<=1e-6 for x in values)
    ranks=list(range(higher+1,higher+ties+1));assert ranks
    return np.array([sum(1/r if r<=25 else 0 for r in ranks)/ties,sum(r==1 for r in ranks)/ties,sum(r<=3 for r in ranks)/ties,sum(r<=25 for r in ranks)/ties])

def main():
    assert not (HERE/'COMPLETED_REVIEW.json').exists();start=time.monotonic();pins=read(HERE/'RUN_FREEZE.json')['files']
    for path,h in pins.items():assert sha(ROOT/path)==h,path
    freeze=read(HERE/'PREDICTION_FREEZE.json')
    for path,h in freeze['files'].items():assert sha(HERE/'predictions'/path)==h,path
    p=loadz(HERE/'predictions/public_scores.npz');a=loadz(HERE/'inputs/queries.npz');w=loadz(HERE/'inputs/view_weights.npz');m=loadz(HERE/'evaluation/metrics.npz');roster=pd.read_parquet(HERE/'inputs/evaluation_roster.parquet');c=pd.read_parquet(HERE/'inputs/candidates.parquet');r=read(HERE/'RESULTS.json');names=p['names'].tolist();checked=0;weighted=0;error=0.
    assert r['rare_queries']==int(roster.rare.sum()) and r['queries']==len(roster)
    for q,row in enumerate(roster.itertuples(index=False)):
        cl,ch=a['candidate_offsets'][q:q+2];vl,vh=a['view_offsets'][q:q+2];sl,sh=p['spectrum_offsets'][q:q+2];assert sh-sl==(vh-vl)*(ch-cl)
        keys=c.key.iloc[cl:ch].astype(str).tolist();unique=sorted(set(keys));lookup={key:i for i,key in enumerate(unique)};truth=lookup.get(row.key,-1)
        for wi,name in enumerate(names):
            weights=w[name][vl:vh];assert np.isfinite(weights).all() and (weights>=0).all() and abs(weights.sum()-1)<2e-6
            for mi in range(3):
                raw=p['per_spectrum'][mi,sl:sh].reshape(vh-vl,ch-cl);got=sum(float(weight)*raw[j].astype(float) for j,weight in enumerate(weights/weights.sum()));err=float(abs(got-p['scores'][mi,wi,cl:ch]).max());error=max(error,err);assert err<1e-10;weighted+=1
            x=p['scores'][1:3,wi,cl:ch];ensemble=((x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1e-6)).mean(0)
            for mi in range(4):
                values=p['scores'][mi,wi,cl:ch] if mi<3 else ensemble;grouped=np.full(len(unique),-np.inf)
                for key,value in zip(keys,values):grouped[lookup[key]]=max(grouped[lookup[key]],float(value))
                expected=independent_metric(grouped,truth);np.testing.assert_allclose(expected,m['metrics'][mi,wi,q],rtol=0,atol=1e-12);checked+=1
    for mi,model in enumerate(m['model_names']):
        for wi,name in enumerate(m['names']):
            for j,key in enumerate(('mrr25','top1','top3','recall25')):assert abs(float(m['metrics'][mi,wi,:,j].mean())-r['reports'][str(model)][str(name)][key])<1e-12
    result=dict(utc=utc(),status='AUDIT_PASSED',scientific_status=r['status'],pinned_files_verified=len(pins),weighted_candidate_vectors_recomputed=weighted,weighted_score_max_error=error,rankings_reconstructed=checked,cpu_gpu_replay=freeze['cpu_gpu_raw_score_replay_max_errors'],selected_gate_replay=freeze['selector_replay_max_errors'],seconds=time.monotonic()-start,sealed_read=False,whole_0480_stack=False,result_sha256=sha(HERE/'RESULTS.json'))
    save(HERE/'COMPLETED_REVIEW.json',result)
    lines=['R49 '+r['status'],'Observed timsTOF development; retained Sanpier component, NOT full0.480.',f"queries={r['queries']},scaffolds={r['scaffolds']},rare={r['rare_queries']}"]
    for model in m['model_names']:
        for name in ('uniform','context','per_view','metadata'):lines.append(str(model)+' '+name+': '+str(r['reports'][str(model)][name]))
    lines+=['Primary: '+str(r['contrasts']['heldout']),'Correct assignment: '+str(r['correct_assignment']),'Guards: '+str(r['guards']),'Limitations: '+str(r['limitations']),r['next_action']]
    (HERE/'REVIEWED_RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8');state('COMPLETE_AUDITED_COMPONENT',active_process=False,pid=None,scientific_status=r['status']);log('AUDIT_PASSED',**result)

if __name__=='__main__':main()
