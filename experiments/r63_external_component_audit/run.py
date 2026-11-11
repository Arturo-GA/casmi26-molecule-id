"""CPU-only frozen component diagnosis. No training or parameter selection."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import sys,time,json,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
R63=HERE.parent/'r63_matched_rivals_pilot'
sys.path.insert(0,str(R63))
import common as c
from evaluate import metric,interval
from transfer_evaluate import global_vectors,logits,public_functions
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
R37=HERE.parent/'r37_strong_base_transfer';T=R63/'transfer';R10=HERE.parent/'r10_r8_confirmation_0479_gpu'

def state(stage,**kw):
    c.save(HERE/'state.json',dict(experiment='R63-C',utc=c.utc(),stage=stage,**kw))

def compare(df,panel,a,b):
    aa=df[(df.panel==panel)&(df.arm==a)].sort_values('index')
    bb=df[(df.panel==panel)&(df.arm==b)].sort_values('index')
    assert np.array_equal(aa['index'],bb['index'])
    d=aa.mrr25.to_numpy()-bb.mrr25.to_numpy()
    return dict(n=len(d),delta_mrr25=float(d.mean()),ci95=interval(d,aa.scaffold),
                improved=int((d>1e-12).sum()),harmed=int((d< -1e-12).sum()),
                delta_top1=float(aa.top1.mean()-bb.top1.mean()),
                delta_recall25=float(aa.recall25.mean()-bb.recall25.mean()))

def main():
    began=time.monotonic();assert not (HERE/'STARTED.json').exists(),'Reconcile, do not rerun'
    c.disk();c.save(HERE/'STARTED.json',dict(utc=c.utc(),pid=os.getpid()))
    state('VERIFYING_FROZEN_INPUTS',active_process=True,pid=os.getpid())
    for n,h in c.read(T/'PREDICTION_FREEZE.json')['files'].items():assert c.sha(T/n)==h,n
    for n,h in c.read(T/'RANKING_FREEZE.json')['files'].items():assert c.sha(T/n)==h,n
    for n,h in c.read(T/'INPUT_FREEZE.json')['sources'].items():assert c.sha(c.ROOT/n)==h,n
    src=[Path(__file__),HERE/'PROTOCOL.txt',R63/'evaluate.py',R63/'transfer_evaluate.py',R63/'common.py',
         T/'INPUT_FREEZE.json',T/'PREDICTION_FREEZE.json',T/'RANKING_FREEZE.json']
    c.save(HERE/'INPUT_FREEZE.json',dict(utc=c.utc(),sources={str(p.relative_to(c.ROOT)):c.sha(p) for p in src},
                                      already_observed_development=True,new_labels_read=False))
    pools=c.read(R37/'inputs/candidate_pools.json');bits=np.load(R37/'inputs/fingerprints.npy')
    zs=logits('external_query',global_vectors());names=list(zs);fuse,_=public_functions()
    with np.load(R37/'predictions/candidate_scores.npz') as z:old={k:z[k] for k in z.files}
    with np.load(T/'external_orders.npz') as z:fused={k:z[k] for k in z.files}
    scores={a:[] for a in names};offsets=[0];maxerr=0.;leaders={a:0 for a in names};changes={a:0 for a in names}
    for q,pool in enumerate(pools):
        reps=np.array(sorted({r for v in pool['identities'] for r in v['representations']}),int)
        where={int(r):i for i,r in enumerate(reps)}
        values=np.unpackbits(bits[reps],axis=1).astype(float)@np.column_stack([np.asarray(zs[a][q],float) for a in names])
        lo,hi=fused['offsets'][q:q+2]
        assert lo==offsets[-1]
        for j,a in enumerate(names):
            v=np.array([max(values[where[r],j] for r in item['representations']) for item in pool['identities']])
            assert np.isfinite(v).all();scores[a].append(v)
            order=fuse(pool,v,'fp',.10);assert np.array_equal(order,fused[a][lo:hi]),(a,q)
            leaders[a]+=int(order[0]!=0);changes[a]+=int(not np.array_equal(order,np.arange(len(order))))
            if a=='frozen':maxerr=max(maxerr,float(np.max(abs(v-old['fp'][lo:hi]))))
        offsets.append(int(hi))
    assert maxerr<1e-8;assert not any(leaders.values())
    path=HERE/'scores.npz';np.savez_compressed(path,offsets=np.array(offsets),**{a:np.concatenate(v) for a,v in scores.items()})
    c.save(HERE/'SCORE_FREEZE.json',dict(utc=c.utc(),files={path.name:c.sha(path)},r34_max_replay_error=maxerr,
        fused_replays=len(pools)*len(names),new_labels_read=False,alpha_search=False))
    labelpath=R10/'upload/labels.json'
    c.save(HERE/'LABEL_JOIN.json',dict(utc=c.utc(),source_sha256=c.sha(labelpath),score_freeze_sha256=c.sha(HERE/'SCORE_FREEZE.json'),observed_only=True))
    labels={v['molecule_id']:v for v in c.read(labelpath)};rows=[];complement={};truth_counts=dict(in_context=0,supported=0,base25=0)
    for a in ('frozen','mass','mixture'):
        complement[a]=dict(unique_top1=0,recovers_base_wrong=0,harms_base_right=0,raw_leader_changes_from_frozen=0)
    for q,pool in enumerate(pools):
        lab=labels[pool['molecule_id']];items=pool['identities'];keys=[x['key'] for x in items]
        true=keys.index(lab['key']) if lab['key'] in keys else None
        supported=np.array([x['supported'] for x in items],bool)
        truth_counts['in_context']+=int(true is not None);truth_counts['supported']+=int(true is not None and supported[true]);truth_counts['base25']+=int(true is not None and true<25)
        selections={'full_context':np.flatnonzero(supported),'base25_only':np.flatnonzero(supported & (np.arange(len(items))<25))}
        # Answer-dependent restriction is an explicitly labelled oracle diagnostic.
        if true is not None:
            formula=items[true]['formula']
            selections['oracle_same_formula']=np.flatnonzero(supported & np.array([x['formula']==formula for x in items]))
        else:selections['oracle_same_formula']=np.array([],int)
        for panel,idx in selections.items():
            hit=np.flatnonzero(idx==true) if true is not None else np.array([],int);t=int(hit[0]) if len(hit) else None
            for a in names:
                v=scores[a][q][idx];m=metric(v,t)
                rows.append(dict(panel=panel,index=q,arm=a,scaffold=lab['scaffold'],mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[2]),
                                 truth_present=t is not None,candidate_count=len(idx),protected=pool['protected'],historical384=lab['split']=='confirmation'))
        idx=selections['full_context'];r34=idx[np.argmax(scores['frozen'][q][idx])] if len(idx) else None
        for a,record in complement.items():
            val=scores[a][q][idx];top=idx[np.argmax(val)] if len(idx) else None
            unique=bool(len(val) and np.sum(abs(val-val.max())<=1e-6)==1)
            record['unique_top1']+=int(unique);record['raw_leader_changes_from_frozen']+=int(top!=r34)
            record['recovers_base_wrong']+=int(unique and top==true and true!=0)
            record['harms_base_right']+=int(unique and top!=true and true==0)
    df=pd.DataFrame(rows);df.to_csv(HERE/'per_query.csv',index=False)
    reports={}
    for (panel,a),d in df.groupby(['panel','arm']):
        reports[panel+'/'+a]=dict(n=len(d),**{m:float(d[m].mean()) for m in ('mrr25','top1','recall25')})
    for name,mask in [('historical384',df.historical384),('protected',df.protected),('unprotected',~df.protected)]:
        for a,d in df[(df.panel=='full_context')&mask].groupby('arm'):
            reports[name+'/'+a]=dict(n=len(d),**{m:float(d[m].mean()) for m in ('mrr25','top1','recall25')})
    comparisons={}
    for panel in ('full_context','base25_only','oracle_same_formula'):
        for a in ('mass','mixture'):
            for b in ('frozen',a+'_global'):comparisons[f'{panel}/{a}-{b}']=compare(df,panel,a,b)
    comps=[comparisons[f'full_context/{a}-frozen'] for a in ('mass','mixture')]
    decision='RAW_COMPONENT_EXTERNAL_GAIN_NOT_ESTABLISHED'
    if any(v['ci95'][0]>0 for v in comps):decision='RAW_EXTERNAL_COMPONENT_GAIN_WITH_INTEGRATION_LIMITATION'
    result=dict(status='COMPLETE_AUDITED_DIAGNOSTIC',utc=c.utc(),seconds=time.monotonic()-began,decision=decision,reports=reports,
        comparisons=comparisons,truth_counts=truth_counts,complementarity=complement,fusion_changed_leaders=leaders,fusion_changed_lists=changes,
        integration_leader_invariant=dict(base_min_margin=.045,maximum_neural_advantage_upper_bound=.025,alpha=.10),
        no_training=True,no_gpu=True,no_sealed_read=True,no_submission=True,
        caveats=['Previously observed Orbitrap/unknown-CE development','Fixed historical candidate context, not open retrieval','No full0.480 increment established','One R63 training seed','Oracle-formula diagnostic is not a deployable prediction'],
        per_query_sha256=c.sha(HERE/'per_query.csv'),score_freeze_sha256=c.sha(HERE/'SCORE_FREEZE.json'))
    c.save(HERE/'RESULTS.json',result);state('COMPLETE_AUDITED_DIAGNOSTIC',active_process=False,decision=decision)
    cycle=c.read(c.ROOT/'experiments/research_cycle_20261104.json')
    cycle.update(updated_utc=c.utc(),current_experiment='R63-C',active_process=False,next_action='MATCHED_LEGACY_CONTINUATION_AND_SEED_CONTROL')
    cycle['coordinator']=dict(experiment='R63-C',active=False,single_job_only=True)
    for e in cycle['experiments']:
        if e['id']=='R63-C':e.update(stage='COMPLETE_AUDITED_DIAGNOSTIC',scientific_status=decision)
    c.save(c.ROOT/'experiments/research_cycle_20261104.json',cycle)
    with (c.ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:f.write('\n\n'+c.utc()+' R63-C '+decision+';frozen scores only,512observed,CPU1,noreserve/GPU/submission;fusion.10leaderinvariance verified.\n')
    print(json.dumps(dict(decision=decision,comparisons=comparisons,reports=reports,complementarity=complement)),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        state('FAILED_INSPECT_NO_RETRY',active_process=False,error=repr(exc),traceback=traceback.format_exc());raise
