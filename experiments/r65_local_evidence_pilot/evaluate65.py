"""Observed development only; paired local/global comparison fixed in protocol."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common65 import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
from evaluate import metric,interval
from transfer_evaluate import public_functions

def loadnpz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def contrast(df,panel,a,b,indices=None):
    d=df[df.panel==panel]
    if indices is not None:d=d[d['index'].isin(indices)]
    aa=d[d.arm==a].sort_values('index');bb=d[d.arm==b].sort_values('index');assert np.array_equal(aa['index'],bb['index'])
    delta=aa.mrr25.to_numpy()-bb.mrr25.to_numpy()
    return dict(n=len(delta),delta_mrr25=float(delta.mean()),ci95=interval(delta,aa.scaffold),improved=int((delta>1e-12).sum()),harmed=int((delta< -1e-12).sum()),
                delta_top1=float(aa.top1.mean()-bb.top1.mean()),delta_recall25=float(aa.recall25.mean()-bb.recall25.mean()))

def main():
    began=time.monotonic();assert not(HERE/'RESULTS.json').exists()
    for n,h in read(HERE/'SCORE_FREEZE.json')['files'].items():assert sha(HERE/n)==h,n
    for n,h in read(HERE/'TRAINING_COMPLETE.json')['files'].items():assert sha(HERE/n)==h,n
    for n,h in read(HERE/'RUN_FREEZE.json')['files'].items():assert sha(ROOT/n)==h,n
    paths=[R32/'data/training_identities.parquet',R63/'inputs/internal_ids.npy',R63/'inputs/fit_check_ids.npy',R10/'upload/labels.json']
    save(HERE/'LABEL_JOIN.json',dict(utc=utc(),label_sources={str(p.relative_to(ROOT)):sha(p) for p in paths},score_freeze_sha256=sha(HERE/'SCORE_FREEZE.json'),observed_development=True))
    cat=pd.read_parquet(R35/'catalogue/representations.parquet',columns=['key']);keys=np.unique(cat.key.to_numpy())
    meta=pd.read_parquet(R32/'data/training_identities.parquet');valid=np.load(R63/'inputs/swap_valid.npy');rows=[]
    for panel in ('internal','fit_check'):
        arr=loadnpz(HERE/f'{panel}_scores.npz');ids=np.load(R63/f'inputs/{panel}_ids.npy')
        for q,identity in enumerate(ids):
            lab=meta.iloc[int(identity)];lo,hi=arr['offsets'][q:q+2];kk=keys[arr['ids'][lo:hi]];hit=np.flatnonzero(kk==lab.key);true=int(hit[0]) if len(hit) else None
            for a,v in arr.items():
                if a in ('ids','offsets') or (a=='local_swap' and not valid[q]):continue
                m=metric(v[lo:hi],true);rows.append(dict(panel=panel,index=q,arm=a,scaffold=str(lab.scaffold_group),mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[2]),truth_present=true is not None))
    labels={v['molecule_id']:v for v in read(R10/'upload/labels.json')};pools=read(R37/'inputs/candidate_pools.json');raw=loadnpz(HERE/'external_scores.npz');order=loadnpz(HERE/'external_orders.npz');_,om=public_functions()
    for q,pool in enumerate(pools):
        lab=labels[pool['molecule_id']];kk=[v['key'] for v in pool['identities']];true=kk.index(lab['key']) if lab['key'] in kk else None
        eligible=np.flatnonzero([v['supported'] for v in pool['identities']]);hit=np.flatnonzero(eligible==true) if true is not None else [];t=int(hit[0]) if len(hit) else None;lo,hi=raw['offsets'][q:q+2]
        for a in list(ARMS)+['frozen']:
            own=metric(raw[a][lo:hi][eligible],t);fused,_=om(order[a][lo:hi],true if true is not None else -1)
            for panel,m in [('external_raw512',own),('external_fused512',fused[[0,1,3]])]:
                rows.append(dict(panel=panel,index=q,arm=a,scaffold=lab['scaffold'],mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[2]),truth_present=t is not None if panel=='external_raw512' else true is not None))
        m,_=om(np.arange(len(kk)),true if true is not None else -1);rows.append(dict(panel='external_fused512',index=q,arm='public_base',scaffold=lab['scaffold'],mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[3]),truth_present=true is not None))
    df=pd.DataFrame(rows);df.to_csv(HERE/'per_query.csv',index=False);reports={}
    for (panel,a),d in df.groupby(['panel','arm']):reports[f'{panel}/{a}']=dict(n=len(d),**{m:float(d[m].mean()) for m in ('mrr25','top1','recall25')})
    # Independent archived baseline replay, including the exact membership denominator.
    transfer=read(HERE.parent/'r63_continuation_control/RESULTS.json')['reports']
    for panel,oldpanel in [('internal','internal'),('fit_check','fit_check'),('external_raw512','external_raw512'),('external_fused512','external_fused512')]:
        for m in ('mrr25','top1','recall25'):assert abs(reports[f'{panel}/frozen'][m]-transfer[f'{oldpanel}/mass16_context'][m])<1e-10,(panel,m)
    comparisons={}
    for panel in ('internal','fit_check','external_raw512','external_fused512'):
        for a,b in [('local','global'),('local','linear'),('local','frozen'),('global','frozen'),('linear','frozen')]:comparisons[f'{panel}/{a}-{b}']=contrast(df,panel,a,b)
    comparisons['internal/local-local_swap']=contrast(df,'internal','local','local_swap',np.flatnonzero(valid))
    comparisons['external_fused512/local-public_base']=contrast(df,'external_fused512','local','public_base')
    primary=comparisons['internal/local-global'];external=comparisons['external_raw512/local-global']
    decision='LOCAL_ACCESS_INCREMENT_NOT_ESTABLISHED'
    if primary['ci95'][0]>0 and comparisons['internal/local-frozen']['ci95'][0]>0:decision='LOCAL_ACCESS_OWN_DOMAIN_PILOT_SIGNAL_REQUIRES_REPLICATION'
    if decision.startswith('LOCAL_ACCESS_OWN') and external['ci95'][0]>0:decision='LOCAL_ACCESS_TWO_DOMAIN_DEVELOPMENT_SIGNAL_REQUIRES_REPLICATION'
    if primary['ci95'][1]<0:decision='LOCAL_ACCESS_HARMS_VERSUS_MATCHED_GLOBAL_HEAD'
    result=dict(status='COMPLETE_AUDITED_REPRESENTATION_PILOT',utc=utc(),seconds=time.monotonic()-began,decision=decision,reports=reports,comparisons=comparisons,
        caveats=['One head-training seed on observed development','Encoder frozen, no new encoder or atom graph tested','R10 fixed historical context, unknown energy and different domain','No full0.480 comparison or untouched confirmation','Swap control n29 only; preserve native global features'],
        no_submission=True,no_reserved_read=True,per_query_sha256=sha(HERE/'per_query.csv'),score_freeze_sha256=sha(HERE/'SCORE_FREEZE.json'))
    save(HERE/'RESULTS.json',result)
    cycle=read(ROOT/'experiments/research_cycle_20261104.json');cycle.update(updated_utc=utc(),current_experiment='R65-A',active_process=False,next_action='REVIEW_LOCAL_ACCESS_PILOT_BEFORE_REPLICATION_OR_PARTIAL_ENCODER_TUNING')
    cycle['coordinator']=dict(experiment='R65-A',active=False,single_job_only=True)
    for e in cycle['experiments']:
        if e['id']=='R65-A':e.update(stage='COMPLETE_AUDITED_REPRESENTATION_PILOT',scientific_status=decision)
    save(ROOT/'experiments/research_cycle_20261104.json',cycle)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:f.write('\n\n'+utc()+' R65-A '+decision+';frozenencoder/allpeaks/3heads/2400steps,observeddevelopment,noreserve/submission;remindersPAUSED.\n')
    print(c.json.dumps(dict(decision=decision,primary=primary,external=external)),flush=True)
if __name__=='__main__':main()
