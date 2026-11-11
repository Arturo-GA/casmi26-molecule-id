import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commonf import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
from evaluate import metric
from evaluate65 import contrast,loadnpz
from pure65 import public_functions
sys.path.insert(0,str(D))
from evaluated import metrics,clusters,compare,METRICS

def main():
    began=time.monotonic();assert not(R/'RESULTS.json').exists()
    for n,h in c.read(R/'RUN_FREEZE.json')['files'].items():assert c.sha(c.ROOT/n)==h,n
    for manifest in ('TRAINING_COMPLETE.json','SCORE_FREEZE.json'):
        for n,h in c.read(R/manifest)['files'].items():assert c.sha(R/n)==h,n
    label_paths=[c.R32/'data/training_identities.parquet',c.R34/'inputs/development_ids.npy',c.R10/'upload/labels.json']
    c.save(R/'EVALUATION_JOIN.json',dict(utc=c.utc(),labels={str(p.relative_to(c.ROOT)):c.sha(p) for p in label_paths},
           score_freeze_sha256=c.sha(R/'SCORE_FREEZE.json'),pair_labels_known_in_design=True,observed_development=True))
    meta=pd.read_parquet(c.R32/'data/training_identities.parquet');keys=np.unique(pd.read_parquet(c.R35/'catalogue/representations.parquet',columns=['key']).key.to_numpy())
    ids=np.load(c.R34/'inputs/development_ids.npy');arr=loadnpz(R/'outer_scores.npz');rows=[];names=list(ARMS)+['baseline','frozen']
    for q,i in enumerate(ids):
        lo,hi=arr['offsets'][q:q+2];lab=meta.iloc[int(i)];hit=np.flatnonzero(keys[arr['ids'][lo:hi]]==lab.key);true=int(hit[0]) if len(hit) else None
        for name in names:
            m=metric(arr[name][lo:hi],true);rows.append(dict(panel='outer4096',index=q,arm=name,scaffold=lab.scaffold_group,
                mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[2])))
    labs={v['molecule_id']:v for v in c.read(c.R10/'upload/labels.json')};pools=c.read(c.R37/'inputs/candidate_pools.json')
    raw=loadnpz(R/'external_scores.npz');orders=loadnpz(R/'external_orders.npz');_,ordered=public_functions()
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
    df=pd.DataFrame(rows);assert len(df)==26112 and not df.duplicated(['panel','index','arm']).any();df.to_csv(R/'per_query.csv',index=False)
    reports={f'{p}/{a}':dict(n=len(g),**{m:float(g[m].mean()) for m in ('mrr25','top1','recall25')}) for (p,a),g in df.groupby(['panel','arm'])}
    previous=c.read(E/'RESULTS.json')['reports']
    for panel in ('outer4096','external_raw512','external_fused512'):
        for name,old in [('baseline','baseline'),('frozen','frozen'),('pair_only','pair_unfrozen')]:
            for m in ('mrr25','top1','recall25'):assert abs(reports[f'{panel}/{name}'][m]-previous[f'{panel}/{old}'][m])<1e-12
    comparisons={}
    for panel in ('outer4096','external_raw512','external_fused512'):
        for aa,bb in [('replay_kd','replay'),('replay','pair_only')]+[(a,'baseline') for a in ARMS]:
            comparisons[f'{panel}/{aa}-{bb}']=contrast(df,panel,aa,bb)
    comparisons['external_fused512/replay_kd-public_base']=contrast(df,'external_fused512','replay_kd','public_base')
    # Reciprocal known-pair diagnostics: same masks, formula weighting and clusters.
    cases=pd.read_parquet(D/'cases.parquet');pairs=pd.read_parquet(D/'pairs.parquet');identities=pd.read_parquet(D/'identities.parquet')
    frame=cases.merge(pairs.drop(columns=['qa','qb']),on='pair',validate='many_to_one').sort_values('case').reset_index(drop=True)
    ps=loadnpz(R/'pair_scores.npz');pieces=[]
    for name,score in ps.items():
        part=frame[['case','pair','setting','formula']].copy();part['arm']=name
        for key,value in metrics(score,ps['frozen']).items():part[key]=value
        pieces.append(part)
    pair_table=pd.concat(pieces,ignore_index=True);assert len(pair_table)==5665*9
    pair_table.to_csv(R/'per_pair_case.csv',index=False)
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
        for aa,bb in [('replay_kd','replay'),('replay','pair_only'),('replay_kd','baseline'),
                      ('replay_kd','prior'),('replay_kd','replay_kd_swap'),('replay','replay_swap')]:
            pair_comparisons[f'{label}/{aa}-{bb}']=compare(pair_table,selected,aa,bb,mapping)
    broad=comparisons['outer4096/replay_kd-baseline']
    paired=pair_comparisons['primary_shared_tims/replay_kd-baseline']['both_correct']
    margin=c.read(R/'config.json')['noninferiority_margin_mrr']
    ni=broad['ci95'][0]>-margin; pair_gain=paired['ci95_components'][0]>0
    decision='REPLAY_PRESERVATION_INCREMENT_NOT_ESTABLISHED'
    if ni:decision='BROAD_QUALITY_PRESERVED_WITHOUT_ISOMER_INCREMENT'
    if ni and pair_gain:decision='REPLAY_PRESERVATION_PILOT_SIGNAL_REQUIRES_REPLICATION'
    if broad['ci95'][1]<-margin:decision='REPLAY_PRESERVATION_EXCEEDS_ALLOWED_REGRESSION'
    primary=dict(arm='replay_kd',noninferiority_margin_mrr=margin,broad_noninferiority_established=ni,
        paired_increment_established=pair_gain,broad_regression_established=broad['ci95'][1]<0,
        K_minus_M=comparisons['outer4096/replay_kd-replay'],M_minus_P=comparisons['outer4096/replay-pair_only'])
    result=dict(status='COMPLETE_PILOT_PENDING_REVIEW',utc=c.utc(),seconds=time.monotonic()-began,decision=decision,
        primary=primary,reports=reports,comparisons=comparisons,pair_reports=pair_reports,pair_comparisons=pair_comparisons,pair_support=support,
        per_query_sha256=c.sha(R/'per_query.csv'),per_pair_sha256=c.sha(R/'per_pair_case.csv'),
        no_reserve_evaluation=True,no_submission=True,
        caveats=['One fixed head initialization; observed development only','Original pretraining exposure remains',
        'Pair construction supplies true answer candidates; not blind or open identification',
        'Pair-only control reused with verified identical update contract; replay adds supervised exposure',
        'M and K identical examples and updates; K adds teacher ranking KL on FIT only',
        'Close-isomer strata small; rare replay support does not prove rare-isomer recognition',
        'Historical external fusion, no operational0.480 increment measured'])
    c.save(R/'RESULTS.json',result);cycle('COMPLETE_PENDING_REVIEW',scientific_status=decision)
    with (c.ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:
        f.write('\n\n'+c.utc()+' R65-F '+decision+'; fixed FIT replay pilot P/M/K, P reused, M/K matched, no search, no reserve/submission; reminders PAUSED.\n')
    print(c.c.json.dumps(dict(decision=decision,broad=broad,paired=paired)),flush=True)

if __name__=='__main__':main()
