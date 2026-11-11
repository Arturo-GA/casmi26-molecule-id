"""R65-D evaluation; unique module name avoids legacy helper import collisions."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commond import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
METRICS=('both_correct','direction_accuracy','same_preference','any_tie','reciprocal_margin','correction_specific_margin')

def metrics(scores,base):
    ma=scores[:,0,0]-scores[:,0,1];mb=scores[:,1,1]-scores[:,1,0]
    ba=base[:,0,0]-base[:,0,1];bb=base[:,1,1]-base[:,1,0]
    ta=abs(ma)<=1e-6;tb=abs(mb)<=1e-6
    return dict(margin_a=ma,margin_b=mb,both_correct=((ma>1e-6)&(mb>1e-6)).astype(float),
        direction_accuracy=((ma>1e-6).astype(float)+.5*ta+(mb>1e-6).astype(float)+.5*tb)/2,
        same_preference=(((ma>1e-6)&(mb< -1e-6))|((mb>1e-6)&(ma< -1e-6))).astype(float),
        any_tie=(ta|tb).astype(float),reciprocal_margin=ma+mb,correction_specific_margin=ma+mb-ba-bb)

def clusters(frame,identities):
    parent={}
    def root(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def join(x,y):
        rx,ry=root(x),root(y)
        if rx!=ry:parent[ry]=rx
    for row in frame.itertuples():
        f=('formula',row.formula)
        for q in (row.qa,row.qb):
            meta=identities.iloc[int(q)];join(f,('identity',meta.identity_group));join(f,('canonical',meta.connectivity_key))
            if meta.nonempty_scaffold:join(f,('scaffold',meta.nonempty_scaffold))
    return {f:root(('formula',f)) for f in sorted(frame.formula.unique())}

def bootstrap(values,groups):
    values=np.asarray(values,float);_,ix=np.unique(np.asarray(groups).astype(str),return_inverse=True)
    count=np.bincount(ix);sums=np.bincount(ix,weights=values);n=len(count)
    if n<2:return None
    rng=np.random.default_rng(65068);boot=[]
    for _ in range(2000):
        draw=rng.integers(0,n,n);boot.append(float(sums[draw].sum()/count[draw].sum()))
    return np.quantile(boot,[.025,.975]).tolist()

def compare(table,frame,a,b,groupmap):
    aa=table[table.arm==a].set_index('case').loc[frame.case]
    bb=table[table.arm==b].set_index('case').loc[frame.case]
    out={}
    for metric in ('both_correct','direction_accuracy','correction_specific_margin'):
        d=aa[metric].to_numpy()-bb[metric].to_numpy()
        byformula=pd.DataFrame(dict(formula=frame.formula.to_numpy(),delta=d)).groupby('formula').delta.mean()
        group=[str(groupmap[f]) for f in byformula.index]
        out[metric]=dict(formula_weighted_delta=float(byformula.mean()),pair_weighted_delta=float(d.mean()),
             ci95_components=bootstrap(byformula,group),ci95_formula_sensitivity=bootstrap(byformula,byformula.index),
             improved_pairs=int((d>1e-12).sum()),harmed_pairs=int((d< -1e-12).sum()))
    return out

def main():
    began=time.monotonic();assert not(D/'RESULTS.json').exists()
    for n,h in c.read(D/'PREPARED.json')['files'].items():assert c.sha(c.ROOT/n)==h,n
    freeze=c.read(D/'SCORE_FREEZE.json')
    for n,h in freeze['files'].items():assert c.sha(D/n)==h,n
    with np.load(D/'scores.npz') as z:scores={k:z[k] for k in z.files}
    cases=pd.read_parquet(D/'cases.parquet');pairs=pd.read_parquet(D/'pairs.parquet');ids=pd.read_parquet(D/'identities.parquet')
    frame=cases.merge(pairs.drop(columns=['qa','qb']),on='pair',how='left',validate='many_to_one').sort_values('case').reset_index(drop=True)
    assert np.array_equal(frame.case,np.arange(len(frame)))
    values=[]
    for arm,score in scores.items():
        row=frame[['case','pair','setting','formula']].copy();row['arm']=arm
        for key,value in metrics(score,scores['frozen']).items():row[key]=value
        values.append(row)
    table=pd.concat(values,ignore_index=True)
    for kind in ('query','prior','swap'):
        group=table[table.arm.isin([f'{kind}_{s}' for s in SEEDS])]
        assert (group.groupby('case').size()==3).all()
        avg=group.groupby(['case','pair','setting','formula'],sort=True)[['margin_a','margin_b',*METRICS]].mean().reset_index()
        avg['arm']=f'mean_{kind}';table=pd.concat([table,avg],ignore_index=True)
    assert len(table)==len(frame)*13 and not table.duplicated(['case','arm']).any()
    table.to_csv(D/'per_case.csv',index=False)
    strata={
        'primary_shared_tims':(frame.setting=='shared')&frame.matched_tims,
        'matched_tims':(frame.setting=='matched')&frame.matched_tims,
        'native_all':frame.setting=='native',
        'native_conditions_equal':(frame.setting=='native')&frame.native_conditions_equal,
        'shared_same_scaffold':(frame.setting=='shared')&frame.matched_tims&frame.same_scaffold,
        'shared_close065':(frame.setting=='shared')&frame.matched_tims&(frame.tanimoto>=.65),
        'shared_rare':(frame.setting=='shared')&frame.any_rare,
        'shared_other_instrument':(frame.setting=='shared')&~frame.matched_tims,
    }
    reports={};comparisons={};support={}
    for label,mask in strata.items():
        selected=frame[mask].copy();n=len(selected)
        if not n:support[label]=dict(pairs=0);continue
        gm=clusters(selected,ids);cnt=pd.Series([str(g) for g in gm.values()]).value_counts()
        support[label]=dict(pairs=n,formulas=selected.formula.nunique(),identities=len(set(selected.qa)|set(selected.qb)),
            components=len(cnt),largest_component_formula_fraction=float(cnt.max()/cnt.sum()),
            interval_support_usable=bool(len(cnt)>=2 and cnt.max()/cnt.sum()<=.25),
            median_tanimoto=float(selected.tanimoto.median()),same_scaffold_pairs=int(selected.same_scaffold.sum()))
        sub=table[table.case.isin(selected.case)]
        for arm,part in sub.groupby('arm'):
            macro=part.groupby('formula')[list(METRICS)].mean().mean()
            reports[f'{label}/{arm}']=dict(pairs=len(part),formula_weighted={m:float(macro[m]) for m in METRICS},
                                         pair_weighted={m:float(part[m].mean()) for m in METRICS})
        for aa,bb in [('mean_query','mean_prior'),('mean_query','mean_swap'),('mean_query','frozen')]:
            comparisons[f'{label}/{aa}-{bb}']=compare(table,selected,aa,bb,gm)
        if label=='primary_shared_tims':
            for seed in SEEDS:comparisons[f'{label}/query_{seed}-prior_{seed}']=compare(table,selected,f'query_{seed}',f'prior_{seed}',gm)
    primary='primary_shared_tims';q_p=comparisons[f'{primary}/mean_query-mean_prior']['both_correct']
    q_s=comparisons[f'{primary}/mean_query-mean_swap']['both_correct']
    positive=all(comparisons[f'{primary}/query_{s}-prior_{s}']['both_correct']['formula_weighted_delta']>0 for s in SEEDS)
    usable=support[primary]['interval_support_usable']
    supported=usable and positive and all(v['ci95_components'] is not None and v['ci95_components'][0]>0 for v in (q_p,q_s))
    decision='RECIPROCAL_SPECTRAL_INCREMENT_NOT_ESTABLISHED'
    if supported:decision='RECIPROCAL_SPECTRAL_INCREMENT_ON_OBSERVED_SAME_FORMULA_PAIRS'
    result=dict(status='COMPLETE_DIAGNOSTIC_PENDING_REVIEW',utc=c.utc(),seconds=time.monotonic()-began,decision=decision,
        primary=primary,positive_seed_signs=positive,support=support,reports=reports,comparisons=comparisons,
        all_models_frozen=True,blind_identification=False,labels_used_to_choose_pairs=True,representations_fixed=True,
        no_submission=True,no_reserve_evaluation=True,per_case_sha256=c.sha(D/'per_case.csv'),score_freeze_sha256=c.sha(D/'SCORE_FREEZE.json'),
        caveats=['Observed development, not a new confirmation','True pair supplied: no open-catalogue or Kaggle accuracy claim',
        'Same formula pairs mostly have different scaffolds and low similarity; close/rare strata are small',
        'Shared metadata is a pair-informed diagnostic intervention, not a deployment method',
        'Three seeds measure head initialization only; means are metrics, not an ensemble'])
    c.save(D/'RESULTS.json',result);cycle('COMPLETE_PENDING_REVIEW',scientific_status=decision)
    with (c.ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:
        f.write('\n\n'+c.utc()+' R65-D '+decision+'; frozen reciprocal pair diagnostic; all candidates answer-informed, no blind/retrieval claim, no training/reserve/submission; reminders PAUSED.\n')
    print(c.c.json.dumps(dict(decision=decision,primary_support=support[primary],query_prior=q_p,query_swap=q_s)),flush=True)

if __name__=='__main__':main()
