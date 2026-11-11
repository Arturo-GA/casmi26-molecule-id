import sys,time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from commonc import *
import numpy as np, pandas as pd, pyarrow as pa
pa.set_cpu_count(1); pa.set_io_thread_count(1)
from evaluate65 import loadnpz, contrast
from evaluate import metric
from pure65 import public_functions

def main():
    began = time.monotonic()
    assert not (C/'RESULTS.json').exists()
    verify('RUN_FREEZE.json')
    for manifest in ('TRAINING_COMPLETE.json','SCORE_FREEZE.json'):
        for name, expected in c.read(C/manifest)['files'].items(): assert c.sha(C/name)==expected,name
    labels = [c.R32/'data/training_identities.parquet', c.R34/'inputs/development_ids.npy',
              c.R63/'inputs/internal_ids.npy', c.R10/'upload/labels.json']
    c.save(C/'LABEL_JOIN.json', dict(utc=c.utc(), labels={str(p.relative_to(c.ROOT)):c.sha(p) for p in labels},
           score_freeze_sha256=c.sha(C/'SCORE_FREEZE.json'), observed_development=True))
    keys = np.unique(pd.read_parquet(c.R35/'catalogue/representations.parquet',columns=['key']).key.to_numpy())
    meta = pd.read_parquet(c.R32/'data/training_identities.parquet')
    rows = []
    for panel in ('outer','internal'):
        ids = np.load(c.R34/'inputs/development_ids.npy' if panel=='outer' else c.R63/'inputs/internal_ids.npy')
        arr = loadnpz(C/f'{panel}_scores.npz')
        if panel=='outer': assert (np.load(c.R34/'inputs/identity_role.npy')[ids]==2).all()
        for q, identity in enumerate(ids):
            lo, hi = arr['offsets'][q:q+2]; lab=meta.iloc[int(identity)]
            hit = np.flatnonzero(keys[arr['ids'][lo:hi]]==lab.key)
            true = int(hit[0]) if len(hit) else None
            for name in list(ARMS)+['frozen']:
                m=metric(arr[name][lo:hi],true)
                rows.append(dict(panel='outer4096' if panel=='outer' else 'internal512', index=q,
                     arm=name, scaffold=str(lab.scaffold_group), mrr25=float(m[0]),top1=float(m[1]),
                     recall25=float(m[2]),truth_present=true is not None))
    labs = {v['molecule_id']:v for v in c.read(c.R10/'upload/labels.json')}
    pools=c.read(c.R37/'inputs/candidate_pools.json'); raw=loadnpz(C/'external_scores.npz')
    orders=loadnpz(C/'external_orders.npz'); _,ordered=public_functions()
    for q,pool in enumerate(pools):
        lab=labs[pool['molecule_id']]; kk=[v['key'] for v in pool['identities']]
        true=kk.index(lab['key']) if lab['key'] in kk else None
        eligible=np.flatnonzero([v['supported'] for v in pool['identities']])
        hit=np.flatnonzero(eligible==true) if true is not None else []
        t=int(hit[0]) if len(hit) else None; lo,hi=raw['offsets'][q:q+2]
        for name in list(ARMS)+['frozen']:
            mr=metric(raw[name][lo:hi][eligible],t)
            mf,_=ordered(orders[name][lo:hi],true if true is not None else -1)
            for panel,m in [('external_raw512',mr),('external_fused512',mf[[0,1,3]])]:
                rows.append(dict(panel=panel,index=q,arm=name,scaffold=lab['scaffold'],mrr25=float(m[0]),
                    top1=float(m[1]),recall25=float(m[2]),truth_present=t is not None if panel=='external_raw512' else true is not None))
        m,_=ordered(np.arange(len(kk)),true if true is not None else -1)
        rows.append(dict(panel='external_fused512',index=q,arm='public_base',scaffold=lab['scaffold'],
                         mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[3]),truth_present=true is not None))
    df=pd.DataFrame(rows)
    assert len(df)==39936 and not df.duplicated(['panel','index','arm']).any()
    metrics=['mrr25','top1','recall25']
    for kind in ('query','prior'):
        d=df[df.arm.isin([f'{kind}_{s}' for s in SEEDS])]
        assert (d.groupby(['panel','index']).size()==3).all()
        avg=d.groupby(['panel','index','scaffold'],sort=True)[metrics].mean().reset_index()
        avg['arm']=f'mean_{kind}'; avg['truth_present']=d.groupby(['panel','index','scaffold']).truth_present.first().to_numpy()
        df=pd.concat([df,avg],ignore_index=True)
    df.to_csv(C/'per_query.csv',index=False)
    reports={f'{p}/{n}':dict(n=len(g),**{m:float(g[m].mean()) for m in metrics}) for (p,n),g in df.groupby(['panel','arm'])}
    previous=c.read(B/'RESULTS.json')['reports']
    for panel in ('outer4096','external_raw512','external_fused512'):
        for new,old in [('query_65065','global'),('frozen','frozen')]:
            for m in metrics: assert abs(reports[f'{panel}/{new}'][m]-previous[f'{panel}/{old}'][m])<1e-12
    comps={}
    for panel in ('outer4096','internal512','external_raw512','external_fused512'):
        pairs=[('mean_query','mean_prior'),('mean_query','frozen'),('mean_prior','frozen')]
        pairs += [(f'query_{s}',f'prior_{s}') for s in SEEDS]
        for q,p in pairs: comps[f'{panel}/{q}-{p}']=contrast(df,panel,q,p)
    comps['external_fused512/mean_query-public_base']=contrast(df,'external_fused512','mean_query','public_base')
    primary=comps['outer4096/mean_query-mean_prior']
    consistent=all(comps[f'outer4096/query_{s}-prior_{s}']['delta_mrr25']>0 for s in SEEDS)
    decision='QUERY_DEPENDENCE_NOT_ESTABLISHED_VERSUS_TRAINED_PRIOR'
    if primary['ci95'][0]>0 and consistent:
        decision='QUERY_CONDITIONING_REPLICATED_OVER_TRAINED_PRIOR_ON_OBSERVED_OUTER'
    elif primary['ci95'][1]<0: decision='TRAINED_PRIOR_OUTPERFORMS_QUERY_CONDITIONED_HEAD'
    external=all(comps[f'external_raw512/{q}-{p}']['ci95'][0]>0 for q,p in [('mean_query','mean_prior'),('mean_query','frozen')])
    result=dict(status='COMPLETE_MATCHED_TRAINED_PRIOR_CONTROL',utc=c.utc(),seconds=time.monotonic()-began,
        decision=decision,external_increment_established=external,consistent_seed_signs=consistent,
        reports=reports,comparisons=comps,per_query_sha256=c.sha(C/'per_query.csv'),
        caveats=['Observed development; not a new confirmation','Only head initialization varies across seeds',
                 'Averaged per-query metrics are not a deployable ensemble','Query effects may include acquisition information',
                 'Historical0.479 fixed fusion preserves Top1; operational0.480 increment not tested',
                 'Encoder exposure and external domain differences unchanged'],
        no_reserved_read=True,no_submission=True)
    c.save(C/'RESULTS.json',result)
    update_cycle('COMPLETE_MATCHED_TRAINED_PRIOR_CONTROL',scientific_status=decision)
    with (c.ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:
        f.write('\n\n'+c.utc()+' R65-C '+decision+'; 5 new heads + reused Q65065, three paired initializations; observed development only. No reserve/submission; reminders PAUSED.\n')
    print(c.c.json.dumps(dict(decision=decision,primary=primary,external_increment=external)),flush=True)

if __name__=='__main__': main()
