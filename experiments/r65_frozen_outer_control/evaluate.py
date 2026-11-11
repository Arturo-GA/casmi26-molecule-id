import sys,time
from pathlib import Path
B=Path(__file__).resolve().parent;A=B.parent/'r65_local_evidence_pilot'
sys.path.insert(0,str(A))
import common65 as c
from evaluate65 import loadnpz,contrast
from evaluate import metric
from pure65 import public_functions
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    began=time.monotonic();assert not(B/'RESULTS.json').exists()
    for n,h in c.read(B/'SCORE_FREEZE.json')['files'].items():assert c.sha(B/n)==h,n
    for n,h in c.read(B/'INPUT_FREEZE.json')['files'].items():assert c.sha(c.ROOT/n)==h,n
    paths=[c.R32/'data/training_identities.parquet',c.R34/'inputs/development_ids.npy',c.R10/'upload/labels.json']
    c.save(B/'LABEL_JOIN.json',dict(utc=c.utc(),labels={str(p.relative_to(c.ROOT)):c.sha(p) for p in paths},score_freeze_sha256=c.sha(B/'SCORE_FREEZE.json'),observed_development=True))
    cat=pd.read_parquet(c.R35/'catalogue/representations.parquet',columns=['key']);keys=np.unique(cat.key.to_numpy());meta=pd.read_parquet(c.R32/'data/training_identities.parquet')
    ids=np.load(c.R34/'inputs/development_ids.npy');assert (np.load(c.R34/'inputs/identity_role.npy')[ids]==2).all();arr=loadnpz(B/'outer_scores.npz');rows=[]
    for q,i in enumerate(ids):
        lo,hi=arr['offsets'][q:q+2];lab=meta.iloc[int(i)];hit=np.flatnonzero(keys[arr['ids'][lo:hi]]==lab.key);true=int(hit[0]) if len(hit) else None
        for a,v in arr.items():
            if a in ('ids','offsets'):continue
            m=metric(v[lo:hi],true);rows.append(dict(panel='outer4096',index=q,arm=a,scaffold=str(lab.scaffold_group),mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[2]),truth_present=true is not None))
    labels={v['molecule_id']:v for v in c.read(c.R10/'upload/labels.json')};pools=c.read(c.R37/'inputs/candidate_pools.json');ext=loadnpz(B/'external_centroid.npz');_,ordered=public_functions()
    for q,pool in enumerate(pools):
        lab=labels[pool['molecule_id']];keys=[v['key'] for v in pool['identities']];true=keys.index(lab['key']) if lab['key'] in keys else None
        eligible=np.flatnonzero([v['supported'] for v in pool['identities']]);hit=np.flatnonzero(eligible==true) if true is not None else [];t=int(hit[0]) if len(hit) else None;lo,hi=ext['offsets'][q:q+2]
        raw=metric(ext['scores'][lo:hi][eligible],t);fused,_=ordered(ext['orders'][lo:hi],true if true is not None else -1)
        for panel,m in [('external_raw512',raw),('external_fused512',fused[[0,1,3]])]:rows.append(dict(panel=panel,index=q,arm='global_centroid',scaffold=lab['scaffold'],mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[2]),truth_present=t is not None if panel=='external_raw512' else true is not None))
    df=pd.DataFrame(rows);old=pd.read_csv(A/'per_query.csv');df=pd.concat([df,old[old.panel.isin(['external_raw512','external_fused512'])]],ignore_index=True)
    assert not df.duplicated(['panel','index','arm']).any();assert len(df)==4096*5+512*11
    df.to_csv(B/'per_query.csv',index=False);reports={}
    for (panel,a),g in df.groupby(['panel','arm']):reports[f'{panel}/{a}']=dict(n=len(g),**{m:float(g[m].mean()) for m in ('mrr25','top1','recall25')})
    prior=c.read(c.R63/'transfer/RESULTS.json')['reports']['outer4096/mass']
    for m in ('mrr25','top1','recall25'):assert abs(prior[m]-reports['outer4096/frozen'][m])<1e-12
    comps={}
    for panel in ('outer4096','external_raw512','external_fused512'):
        for a,b in [('global','frozen'),('global','global_centroid'),('global_centroid','frozen'),('local','global'),('linear','frozen')]:comps[f'{panel}/{a}-{b}']=contrast(df,panel,a,b)
    gain=comps['outer4096/global-frozen'];conditioned=comps['outer4096/global-global_centroid']
    decision='GLOBAL_HEAD_BROAD_TRANSFER_NOT_ESTABLISHED'
    if gain['ci95'][0]>0:decision='GLOBAL_HEAD_BROAD_GAIN_QUERY_CONDITIONED_INCREMENT_UNRESOLVED'
    if gain['ci95'][0]>0 and conditioned['ci95'][0]>0:decision='GLOBAL_HEAD_QUERY_CONDITIONED_GAIN_ON_OBSERVED_OUTER'
    result=dict(status='COMPLETE_AUDITED_FROZEN_OUTER',utc=c.utc(),seconds=time.monotonic()-began,decision=decision,reports=reports,comparisons=comps,
                caveats=['Observed development, not a new confirmation','One training seed; no retraining in R65B','Centroid control is not an independently optimized candidate-only model','Query conditioning can use acquisition information as well as chemistry','External scores reused for unchanged arms; historical0.479 fusion'],
                per_query_sha256=c.sha(B/'per_query.csv'),score_freeze_sha256=c.sha(B/'SCORE_FREEZE.json'),no_training=True,no_reserved_read=True,no_submission=True)
    c.save(B/'RESULTS.json',result)
    cycle=c.read(c.ROOT/'experiments/research_cycle_20261104.json');cycle.update(updated_utc=c.utc(),current_experiment='R65-B',active_process=False,next_action='REVIEW_BROAD_GLOBAL_HEAD_AND_CENTROID_CONTROL_BEFORE_NEXT_TRAINING')
    cycle['coordinator']=dict(experiment='R65-B',active=False,single_job_only=True)
    for e in cycle['experiments']:
        if e['id']=='R65-B':e.update(stage='COMPLETE_AUDITED_FROZEN_OUTER',scientific_status=decision)
    c.save(c.ROOT/'experiments/research_cycle_20261104.json',cycle)
    with (c.ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:f.write('\n\n'+c.utc()+' R65-B '+decision+';frozen heads4096,centroidFIT128,external native scores reused,noreserve/training/submission;remindersPAUSED.\n')
    print(c.c.json.dumps(dict(decision=decision,gain=gain,conditioned=conditioned)),flush=True)
if __name__=='__main__':main()
