"""Retrospective layer/difficulty diagnostics, no outcome-dependent tuning."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from datetime import datetime,timezone
from functools import lru_cache
import hashlib,json,importlib.util,time
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
BRIDGE=HERE.parent/'r61_full_base_bridge96';CONTRACT=HERE.parent/'r61_full_base_contract'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,x):(HERE/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def metrics(keys,truth,scores=None):
    assert len(keys)==len(set(keys))
    if truth not in keys:return (0.,0.,0.)
    pos=keys.index(truth)
    if scores is None:
        r=pos+1;return (1./r if r<=25 else 0.,float(r==1),float(r<=25))
    scores=np.asarray(scores,float);scores=np.where(np.isfinite(scores),scores,-np.inf)
    n_greater=int((scores>scores[pos]).sum());n_equal=int((scores==scores[pos]).sum())
    rr=sum(1./r for r in range(n_greater+1,min(25,n_greater+n_equal)+1))/n_equal
    return rr,(1./n_equal if n_greater==0 else 0.),max(0,min(25-n_greater,n_equal))/n_equal
def main():
    start=time.monotonic();assert not(HERE/'RESULTS.json').exists()
    out=BRIDGE/'output';done=read(out/'r61_complete.json');published=read(BRIDGE/'RESULTS.json')
    assert published['decision']=='SATURATED_PANEL_DO_NOT_TRAIN_RESIDUAL_ON_FEW_ERRORS'
    files=[Path(__file__),HERE/'PROTOCOL.txt',BRIDGE/'RESULTS.json',BRIDGE/'per_query.csv',
           CONTRACT/'SOURCE_ROW_ALIGNMENT.json',out/'r61_complete.json',
           ROOT/'experiments/r10_r8_confirmation_0479_gpu/RESULTS.txt',
           ROOT/'experiments/r59b_identity_corrected_integration/RESULTS.txt']
    files += [out/n for n in done['files']]
    for n,h in done['files'].items():assert sha(out/n)==h,n
    save('INPUT_FREEZE.json',dict(utc=datetime.now(timezone.utc).isoformat(),
        retrospective=True,files={str(p.relative_to(ROOT)):sha(p) for p in files}))
    spec=importlib.util.spec_from_file_location('r62_metric',CONTRACT/'upload/metric_key.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    key=lru_cache(maxsize=20000)(mod.metric_key)
    truth=pd.read_csv(BRIDGE/'per_query.csv').set_index('molecule_id')
    baseline=pd.read_csv(out/'submission_baseline0465.csv',dtype=str).set_index('molecule_id')
    final=pd.read_csv(out/'r61_baseline_0480_masked.csv',dtype=str).set_index('molecule_id')
    frames={n:pd.read_parquet(out/name) for n,name in [('neural_public','neural_public.parquet'),
              ('neural_second','neural_ours.parquet'),('neural_ensemble','neural_candidate_features.parquet')]}
    evidence=pd.read_parquet(out/'frozen_candidate_evidence.parquet');rows=[];case_rows=[]
    ids=list(final.index);assert set(ids)==set(truth.index)==set(baseline.index)
    methods=['frozen0465','full0480','neural_public','neural_second','neural_ensemble','ice','gl',
             'main_rank','prefusion_rank','engine2_rank','pubchem_rank']
    for mid in ids:
        t=truth.loc[mid].true_key
        g=evidence[evidence.molecule_id==mid].sort_values('baseline_rank');keys=[key(s) for s in g.smiles]
        assert keys==g.metric_key.tolist() and len(set(keys))==25
        fkeys=[key(s) for s in final.loc[mid].smiles.split(';')]
        bkeys=[key(s) for s in baseline.loc[mid].smiles.split(';')];assert bkeys==keys
        item=dict(molecule_id=mid,stratum=truth.loc[mid].stratum,library_max=float(truth.loc[mid].library_max))
        for name in methods:
            if name=='frozen0465':m=metrics(bkeys,t)
            elif name=='full0480':m=metrics(fkeys,t)
            elif name.startswith('neural_'):
                x=frames[name];s=x[x.molecule_id==mid].set_index('smiles').loc[g.smiles,'neural_score'].to_numpy()
                m=metrics(keys,t,s)
            else:
                s=g[name].to_numpy(dtype=float)
                if name.endswith('_rank'):s=np.where(s>0,-s,-np.inf)
                m=metrics(keys,t,s)
            for metric,val in zip(('mrr25','top1','recall25'),m):item[name+'_'+metric]=float(val)
        assert abs(item['full0480_mrr25']-truth.loc[mid].mrr25)<1e-12
        rows.append(item)
        if truth.loc[mid].top1==0:
            case_rows.append(dict(molecule_id=mid,true_key=t,true_rank_final=int(truth.loc[mid].true_rank),
                true_rank_frozen=bkeys.index(t)+1 if t in bkeys else None,
                formula_confusion=bool(truth.loc[mid].same_formula_reachable_error),
                top1_frozen_key=bkeys[0],top1_final_key=fkeys[0],
                neural_expected_true_rank={n:1./item[n+'_mrr25'] for n in ('neural_public','neural_second','neural_ensemble')},
                library_max=float(truth.loc[mid].library_max)))
    df=pd.DataFrame(rows)
    arms={name:{metric:float(df[name+'_'+metric].mean()) for metric in ('mrr25','top1','recall25')} for name in methods}
    assert abs(arms['full0480']['mrr25']-published['raw']['mrr25'])<1e-12
    assert int(df.full0480_top1.sum())==92
    changed=(df.full0480_mrr25!=df.frozen0465_mrr25)
    dif=df.full0480_mrr25-df.frozen0465_mrr25
    strata={name:dict(n=len(g),top1=int(g.full0480_top1.sum()),mrr25=float(g.full0480_mrr25.mean()))
            for name,g in df.groupby(df.library_max>=.87)}
    result=dict(utc=datetime.now(timezone.utc).isoformat(),status='COMPLETE_RETROSPECTIVE_DIFFICULTY_AUDIT',
        queries=96,arms=arms,arm_scope='Individual source ordering conditional on frozen final25; expected metrics for ties; not whole-engine ablations',
        final_vs_frozen=dict(delta_mrr25=float(dif.mean()),answer_rank_improved=int((dif>0).sum()),
            answer_rank_worsened=int((dif<0).sum()),answer_rank_changed=int(changed.sum()),
            top1_corrected=int(((df.full0480_top1==1)&(df.frozen0465_top1==0)).sum()),
            top1_harmed=int(((df.full0480_top1==0)&(df.frozen0465_top1==1)).sum())),
        high_library_strata={str(k):v for k,v in strata.items()},residual_cases=case_rows,
        historical_R10_observed=dict(n=384,base='0.479',instrument='Orbitrap',energy='unknown',
            top1=132,recall25=251,context_contains=279,mrr25=.421494,
            directly_comparable_to_R61=False,not_a_new_confirmation=True),
        decision='DO_NOT_EXPAND_SATURATED_PANEL_OR_FIT_FOUR_ERRORS;R63_COMPONENT_LEARNING_WITH_DOCUMENTED_EXCLUSIONS',
        perfect_recall_bootstrap_degenerate=True,trained=False,new_gpu_job=False,sealed_read=False,submission=False,
        seconds=time.monotonic()-start)
    df.to_csv(HERE/'per_query_layers.csv',index=False);save('RESULTS.json',result)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
