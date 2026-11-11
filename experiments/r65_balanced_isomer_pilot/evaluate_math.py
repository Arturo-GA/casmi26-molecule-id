import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commone import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
from evaluate import metric
from evaluate65 import contrast,loadnpz
from pure65 import public_functions
sys.path.insert(0,str(D))
from evaluated import metrics,clusters,compare,METRICS

def main():
    began=time.monotonic();assert not(E/'RESULTS.json').exists()
    for n,h in c.read(E/'RUN_FREEZE.json')['files'].items():assert c.sha(c.ROOT/n)==h,n
    for manifest in ('TRAINING_COMPLETE.json','SCORE_FREEZE.json'):
        for n,h in c.read(E/manifest)['files'].items():assert c.sha(E/n)==h,n
    label_paths=[c.R32/'data/training_identities.parquet',c.R34/'inputs/development_ids.npy',c.R10/'upload/labels.json']
    c.save(E/'EVALUATION_JOIN.json',dict(utc=c.utc(),labels={str(p.relative_to(c.ROOT)):c.sha(p) for p in label_paths},
           score_freeze_sha256=c.sha(E/'SCORE_FREEZE.json'),pair_labels_known_in_design=True,observed_development=True))
    meta=pd.read_parquet(c.R32/'data/training_identities.parquet');keys=np.unique(pd.read_parquet(c.R35/'catalogue/representations.parquet',columns=['key']).key.to_numpy())
    ids=np.load(c.R34/'inputs/development_ids.npy');arr=loadnpz(E/'outer_scores.npz');rows=[];names=list(ARMS)+['baseline','frozen']
    for q,i in enumerate(ids):
        lo,hi=arr['offsets'][q:q+2];lab=meta.iloc[int(i)];hit=np.flatnonzero(keys[arr['ids'][lo:hi]]==lab.key);true=int(hit[0]) if len(hit) else None
        for name in names:
            m=metric(arr[name][lo:hi],true);rows.append(dict(panel='outer4096',index=q,arm=name,scaffold=lab.scaffold_group,
                mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[2])))
    labs={v['molecule_id']:v for v in c.read(c.R10/'upload/labels.json')};pools=c.read(c.R37/'inputs/candidate_pools.json')
    raw=loadnpz(E/'external_scores.npz');orders=loadnpz(E/'external_orders.npz');_,ordered=public_functions()
    for q,pool in enumerate(pools):
        lab=labs[pool['molecule_id']];kk=[v['key'] for v in pool['identities']];true=kk.index(lab['key']) if lab['key'] in kk else None
        eligible=np.flatnonzero([v['supported'] for v in pool['identities']]);hit=np.flatnonzero(eligible==true) if true is not None else []
        t=int(hit[0]) if len(hit) else None;lo,hi=raw['offsets'][q:q+2]
        for name in names:
            mr=metric(raw[name][lo:hi][eligible],t);mf,_=ordered(orders[name][lo:hi],true if true is not None else -1)
            for panel,m in [('external_raw512',mr),('external_fused512',mf[[0,1,3]])]:
                rows.append(dict(panel=panel,index=q,arm=name,scaffold=lab['scaffold'],mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[2])))
        m,_=ordered(np.arange(len(kk)),true if true is not None else -1)
        rows.append(dict(panel='external_fused512',index=q,arm='public_base',scaffold=lab['scaffold'],mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[3])))
    df=pd.DataFrame(rows);assert len(df)==26112 and not df.duplicated(['panel','index','arm']).any();df.to_csv(E/'per_query.csv',index=False)
    reports={f'{p}/{a}':dict(n=len(g),**{m:float(g[m].mean()) for m in ('mrr25','top1','recall25')}) for (p,a),g in df.groupby(['panel','arm'])}
    # Identical model weights, recomputed under the same math backend as U.
    # Archive metrics are descriptive sensitivity, never a selection criterion.
    previous=c.read(C/'RESULTS.json')['reports']
    backend_metric_sensitivity={}
    for panel in ('outer4096','external_raw512','external_fused512'):
        for name,old in [('baseline','query_65065'),('frozen','frozen')]:
            backend_metric_sensitivity[f'{panel}/{name}']={m:reports[f'{panel}/{name}'][m]-previous[f'{panel}/{old}'][m] for m in ('mrr25','top1','recall25')}
    assert c.read(E/'BACKEND_FULL_AUDIT.json')['all_scientific_arms_same_math_backend']
    for n,h in c.read(E/'REPAIR_FREEZE.json')['files'].items():assert c.sha(c.ROOT/n)==h,n
    comparisons={}
    for panel in ('outer4096','external_raw512','external_fused512'):
        for aa,bb in [('pair_unfrozen','pair_frozen'),('pair_frozen','ordinary')]+[(a,'baseline') for a in ARMS]:
            comparisons[f'{panel}/{aa}-{bb}']=contrast(df,panel,aa,bb)
    comparisons['external_fused512/pair_unfrozen-public_base']=contrast(df,'external_fused512','pair_unfrozen','public_base')
    # Reciprocal known-pair diagnostics: same masks, formula weighting and clusters.
    cases=pd.read_parquet(D/'cases.parquet');pairs=pd.read_parquet(D/'pairs.parquet');identities=pd.read_parquet(D/'identities.parquet')
    frame=cases.merge(pairs.drop(columns=['qa','qb']),on='pair',validate='many_to_one').sort_values('case').reset_index(drop=True)
    ps=loadnpz(E/'pair_scores.npz');pieces=[]
    for name,score in ps.items():
        part=frame[['case','pair','setting','formula']].copy();part['arm']=name
        for key,value in metrics(score,ps['frozen']).items():part[key]=value
        pieces.append(part)
    pair_table=pd.concat(pieces,ignore_index=True);assert len(pair_table)==5665*9
    pair_table.to_csv(E/'per_pair_case.csv',index=False)
    masks=dict(primary_shared_tims=(frame.setting=='shared')&frame.matched_tims,
        shared_same_scaffold=(frame.setting=='shared')&frame.matched_tims&frame.same_scaffold,
        shared_close065=(frame.setting=='shared')&frame.matched_tims&(frame.tanimoto>=.65),
        matched_tims=(frame.setting=='matched')&frame.matched_tims,native_all=frame.setting=='native')
    pair_reports={};pair_comparisons={};support={}
    for label,mask in masks.items():
        selected=frame[mask];mapping=clusters(selected,identities);ct=pd.Series([str(v) for v in mapping.values()]).value_counts()
        support[label]=dict(pairs=len(selected),formulas=int(selected.formula.nunique()),components=len(ct),largest_component_fraction=float(ct.max()/ct.sum()))
        sub=pair_table[pair_table.case.isin(selected.case)]
        for name,part in sub.groupby('arm'):
            means=part.groupby('formula')[list(METRICS)].mean().mean()
            pair_reports[f'{label}/{name}']={m:float(means[m]) for m in METRICS}
        for aa,bb in [('pair_unfrozen','pair_frozen'),('pair_frozen','ordinary'),('pair_unfrozen','baseline'),
                      ('pair_unfrozen','prior'),('pair_unfrozen','pair_unfrozen_swap'),('pair_frozen','pair_frozen_swap')]:
            pair_comparisons[f'{label}/{aa}-{bb}']=compare(pair_table,selected,aa,bb,mapping)
    broad=comparisons['outer4096/pair_unfrozen-pair_frozen'];paired=pair_comparisons['primary_shared_tims/pair_unfrozen-pair_frozen']['both_correct']
    regression=comparisons['outer4096/pair_unfrozen-baseline']['ci95'][1]<0
    decision='LAST_GLOBAL_LAYER_INCREMENT_NOT_ESTABLISHED'
    if broad['ci95'][0]>0 and paired['ci95_components'][0]>0 and not regression:
        decision='LAST_GLOBAL_LAYER_OWN_DOMAIN_PILOT_SIGNAL_REQUIRES_REPLICATION'
    if regression:decision='LAST_GLOBAL_LAYER_WIDE_RANKING_REGRESSION'
    result=dict(status='COMPLETE_PILOT_PENDING_REVIEW',utc=c.utc(),seconds=time.monotonic()-began,decision=decision,
        reports=reports,backend_metric_sensitivity=backend_metric_sensitivity,comparisons=comparisons,pair_reports=pair_reports,pair_comparisons=pair_comparisons,pair_support=support,
        per_query_sha256=c.sha(E/'per_query.csv'),per_pair_sha256=c.sha(E/'per_pair_case.csv'),
        no_reserve_evaluation=True,no_submission=True,
        caveats=['Inference-only repair after historical fastpath mismatch; all arms now use the training math backend','One fixed head initialization; observed development only','Original pretraining exposure remains',
        'Pair construction supplies the answer candidates; no blind/open identification claim',
        'O and F differ in candidate policy, not a pure balance-only ablation','Only final global layer trainable in U',
        'Close-isomer strata small; no rare-element support in this FIT panel','Historical external fusion, no operational0.480 test'])
    c.save(E/'RESULTS.json',result);cycle('COMPLETE_PENDING_REVIEW',scientific_status=decision)
    with (c.ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:
        f.write('\n\n'+c.utc()+' R65-E '+decision+'; fixed reciprocal FIT pilot O/F/U, same query stream, three passes, no reserve/submission; reminders PAUSED.\n')
    print(c.c.json.dumps(dict(decision=decision,broad=broad,paired=paired)),flush=True)

if __name__=='__main__':main()
