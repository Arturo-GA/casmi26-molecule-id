"""Freeze fixed-policy rankings, then evaluate already observed development only."""
import sys,os,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent;R63=HERE.parent/'r63_matched_rivals_pilot'
sys.path.insert(0,str(R63))
import common as c
from evaluate import metric,interval
from transfer_evaluate import public_functions
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
sys.path.append(str(c.R35))
from retrieval import SHIFTS,window
R37=HERE.parent/'r37_strong_base_transfer';R10=HERE.parent/'r10_r8_confirmation_0479_gpu';T=R63/'transfer'
ARMS=('legacy8','mass8')

def loadnpz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def compare(df,panel,a,b):
    aa=df[(df.panel==panel)&(df.arm==a)].sort_values('index');bb=df[(df.panel==panel)&(df.arm==b)].sort_values('index')
    assert np.array_equal(aa['index'],bb['index']);d=aa.mrr25.to_numpy()-bb.mrr25.to_numpy()
    return dict(n=len(d),delta_mrr25=float(d.mean()),ci95=interval(d,aa.scaffold),improved=int((d>1e-12).sum()),harmed=int((d< -1e-12).sum()),
                delta_top1=float(aa.top1.mean()-bb.top1.mean()),delta_recall25=float(aa.recall25.mean()-bb.recall25.mean()))

def main():
    start=time.monotonic();assert not(HERE/'RESULTS.json').exists();c.disk()
    for n,h in c.read(HERE/'PREDICTION_FREEZE.json')['files'].items():assert c.sha(HERE/n)==h,n
    for n,h in c.read(HERE/'RUN_FREEZE.json')['files'].items():assert c.sha(c.ROOT/n)==h,n
    mu={a:(np.load(HERE/f'predictions/2400_{a}_fit_check.npy').astype(float)-np.load(R63/'predictions/0000_frozen_fit_check.npy').astype(float)).mean(0) for a in ARMS}
    cat=pd.read_parquet(c.R35/'catalogue/representations.parquet');fp=np.load(c.R35/'catalogue/fingerprints.npy',mmap_mode='r')
    keys,groups=np.unique(cat.key.to_numpy(),return_inverse=True);mass=cat.mass.to_numpy();sort=np.argsort(mass,kind='stable');masses=mass[sort]
    outerobs=loadnpz(c.R35/'inputs/development_observed.npz');intobs=loadnpz(c.R35/'inputs/internal_observed.npz')
    positions=np.load(R63/'inputs/internal_positions.npy');valid=np.load(R63/'inputs/swap_valid.npy')
    pairs=np.load(R63/'inputs/fit_check_pairs.npy')
    obs=pd.read_parquet(c.R32/'data/packed_metadata.parquet',columns=['precursor_mz','adduct'])
    shifts=np.array([SHIFTS[a] for a in c.read(c.R32/'target_contract.json')['adducts']]);pre=obs.precursor_mz.to_numpy()[pairs];neutral=pre-shifts[obs.adduct.to_numpy()[pairs]]
    panels=dict(internal=dict(precursor=intobs['precursor'][positions],neutral=intobs['neutral'][positions]),
                fit_check=dict(precursor=pre,neutral=neutral),swap=dict(precursor=intobs['precursor'][positions][valid],neutral=intobs['neutral'][positions][valid]),
                outer4096=outerobs)
    cached=loadnpz(T/'outer_scores.npz');paths=[];max_replay=0.
    for panel,obs in panels.items():
        if panel=='outer4096':
            base=np.load(c.R34/'evaluation/development/best_internal_pretrained_logits.npy',mmap_mode='r')
            prior=np.load(T/'predictions/mass_outer.npy',mmap_mode='r')
        else:
            base=np.load(R63/f'predictions/0000_frozen_{panel}.npy',mmap_mode='r');prior=np.load(R63/f'predictions/2400_mass_{panel}.npy',mmap_mode='r')
        zs={'frozen':base,'mass16_context':prior}
        for a in ARMS:
            path=HERE/(f'predictions/{a}_outer.npy' if panel=='outer4096' else f'predictions/2400_{a}_{panel}.npy')
            zs[a]=np.load(path,mmap_mode='r');zs[a+'_global']=np.asarray(base,float)+mu[a]
        assert all(len(z)==len(base) for z in zs.values())
        buffers={a:[] for a in zs};ids=[];offsets=[0];names=list(zs)
        for q in range(len(base)):
            ix=window(masses,sort,obs['neutral'][q],obs['precursor'][q],20);gi,inv=np.unique(groups[ix],return_inverse=True)
            scores=np.unpackbits(np.asarray(fp[ix]),axis=1).astype(float)@np.column_stack([np.asarray(zs[a][q],float) for a in names])
            for j,a in enumerate(names):
                v=np.full(len(gi),-np.inf);np.maximum.at(v,inv,scores[:,j]);buffers[a].append(v)
                if panel=='outer4096' and a in ('frozen','mass16_context'):
                    lo,hi=cached['offsets'][q:q+2];assert np.array_equal(gi,cached['ids'][lo:hi])
                    old=cached['frozen' if a=='frozen' else 'mass'][lo:hi]
                    if len(old):max_replay=max(max_replay,float(np.max(abs(v-old))))
            ids.append(gi);offsets.append(offsets[-1]+len(gi))
        path=HERE/f'{panel}_scores.npz';np.savez_compressed(path,ids=np.concatenate(ids),offsets=np.array(offsets),**{a:np.concatenate(v) for a,v in buffers.items()});paths.append(path)
        print('SCORED',panel,len(base),flush=True)
    assert max_replay<1e-8,max_replay
    # External scores use the exact fixed historical context and fusion.
    pools=c.read(R37/'inputs/candidate_pools.json');efp=np.load(R37/'inputs/fingerprints.npy')
    base=np.load(R37/'predictions/pretrained_query_logits.npy',mmap_mode='r');zs={'frozen':base,'mass16_context':np.load(T/'predictions/mass_external_query.npy',mmap_mode='r')}
    for a in ARMS:zs[a]=np.load(HERE/f'predictions/{a}_external_query.npy',mmap_mode='r');zs[a+'_global']=np.asarray(base,float)+mu[a]
    fuse,ordered_metric=public_functions();buffers={a:[] for a in zs};orders={a:[] for a in zs};offsets=[0]
    oldraw=loadnpz(HERE.parent/'r63_external_component_audit/scores.npz');oldfused=loadnpz(T/'external_orders.npz')
    for q,pool in enumerate(pools):
        reps=np.array(sorted({r for x in pool['identities'] for r in x['representations']}));where={int(r):i for i,r in enumerate(reps)}
        scores=np.unpackbits(efp[reps],axis=1).astype(float)@np.column_stack([np.asarray(z[q],float) for z in zs.values()])
        lo,hi=oldraw['offsets'][q:q+2];assert offsets[-1]==lo
        for j,a in enumerate(zs):
            v=np.array([max(scores[where[r],j] for r in x['representations']) for x in pool['identities']]);buffers[a].append(v);order=fuse(pool,v,'fp',.10);orders[a].append(order)
            assert order[0]==0
            if a in ('frozen','mass16_context'):
                olda='frozen' if a=='frozen' else 'mass';max_replay=max(max_replay,float(np.max(abs(v-oldraw[olda][lo:hi]))));assert np.array_equal(order,oldfused[olda][lo:hi])
        offsets.append(int(hi))
    assert max_replay<1e-8
    for tag,values in [('external_scores',buffers),('external_orders',orders)]:
        path=HERE/f'{tag}.npz';np.savez_compressed(path,offsets=np.array(offsets),**{a:np.concatenate(v) for a,v in values.items()});paths.append(path)
    c.save(HERE/'RANKING_FREEZE.json',dict(utc=c.utc(),files={p.name:c.sha(p) for p in paths},max_archived_replay_error=max_replay,new_labels_read=False,alpha=.10,alpha_search=False))
    # Only previously observed query labels are joined after rankings are frozen.
    labelpaths=[c.R32/'data/training_identities.parquet',c.R34/'inputs/development_ids.npy',R10/'upload/labels.json']
    c.save(HERE/'LABEL_JOIN.json',dict(utc=c.utc(),label_sources={str(p.relative_to(c.ROOT)):c.sha(p) for p in labelpaths},ranking_freeze_sha256=c.sha(HERE/'RANKING_FREEZE.json'),observed_development=True))
    meta=pd.read_parquet(c.R32/'data/training_identities.parquet');rows=[]
    ids_by_panel={'internal':np.load(R63/'inputs/internal_ids.npy'),'fit_check':np.load(R63/'inputs/fit_check_ids.npy'),
                  'swap':np.load(R63/'inputs/internal_ids.npy')[valid],'outer4096':np.load(c.R34/'inputs/development_ids.npy')}
    for panel,identities in ids_by_panel.items():
        arr=loadnpz(HERE/f'{panel}_scores.npz')
        for q,identity in enumerate(identities):
            lo,hi=arr['offsets'][q:q+2];kk=keys[arr['ids'][lo:hi]];lab=meta.iloc[int(identity)];hits=np.flatnonzero(kk==lab.key);true=int(hits[0]) if len(hits) else None
            for a,v in arr.items():
                if a in ('offsets','ids'):continue
                m=metric(v[lo:hi],true);rows.append(dict(panel=panel,index=q,arm=a,scaffold=str(lab.scaffold_group),mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[2]),truth_present=true is not None))
    labels={v['molecule_id']:v for v in c.read(R10/'upload/labels.json')};raw=loadnpz(HERE/'external_scores.npz');orders=loadnpz(HERE/'external_orders.npz')
    for q,pool in enumerate(pools):
        lab=labels[pool['molecule_id']];kk=[v['key'] for v in pool['identities']];true=kk.index(lab['key']) if lab['key'] in kk else None
        eligible=np.flatnonzero([v['supported'] for v in pool['identities']]);hit=np.flatnonzero(eligible==true) if true is not None else [];t=int(hit[0]) if len(hit) else None
        lo,hi=raw['offsets'][q:q+2]
        for a in zs:
            rawmetric=metric(raw[a][lo:hi][eligible],t);m,_=ordered_metric(orders[a][lo:hi],true if true is not None else -1)
            for panel,values in [('external_raw512',rawmetric),('external_fused512',m[[0,1,3]])]:
                rows.append(dict(panel=panel,index=q,arm=a,scaffold=lab['scaffold'],mrr25=float(values[0]),top1=float(values[1]),recall25=float(values[2]),truth_present=t is not None if panel=='external_raw512' else true is not None))
        m,_=ordered_metric(np.arange(len(kk)),true if true is not None else -1)
        rows.append(dict(panel='external_fused512',index=q,arm='public_base',scaffold=lab['scaffold'],mrr25=float(m[0]),top1=float(m[1]),recall25=float(m[3]),truth_present=true is not None))
    df=pd.DataFrame(rows);df.to_csv(HERE/'per_query.csv',index=False);reports={}
    for (panel,a),g in df.groupby(['panel','arm']):reports[f'{panel}/{a}']=dict(n=len(g),**{m:float(g[m].mean()) for m in ('mrr25','top1','recall25')})
    comparisons={}
    for panel in ('internal','outer4096','external_raw512','external_fused512'):
        for a in ARMS:
            for b in ('frozen',a+'_global','mass16_context'):comparisons[f'{panel}/{a}-{b}']=compare(df,panel,a,b)
        comparisons[f'{panel}/mass8-legacy8']=compare(df,panel,'mass8','legacy8')
    for a in ARMS:comparisons[f'external_fused512/{a}-public_base']=compare(df,'external_fused512',a,'public_base')
    primary=comparisons['outer4096/mass8-legacy8'];ext=comparisons['external_raw512/mass8-legacy8']
    decision='MASS_POLICY_INCREMENT_NOT_ESTABLISHED'
    if primary['ci95'][0]>0:decision='MASS_POLICY_OWN_DOMAIN_INCREMENT_EXTERNAL_UNRESOLVED'
    if primary['ci95'][0]>0 and ext['ci95'][0]>0:decision='MASS_POLICY_TWO_DOMAIN_DEVELOPMENT_SIGNAL_NEEDS_REPLICATION'
    if primary['ci95'][1]<0:decision='LEGACY_POLICY_BETTER_IN_MATCHED_OWN_DOMAIN_CONTROL'
    result=dict(status='COMPLETE_AUDITED_CONTINUATION_CONTROL',utc=c.utc(),seconds=time.monotonic()-start,decision=decision,reports=reports,comparisons=comparisons,
                caveats=['Observed development, not untouched confirmation','Same seed, no independent training replication','Legacy8 sanitized and effective count matched to mass8; not exact full R34 training','Mass16 contextual contrast differs in count/ranking coverage','R10 external is fixed candidate context and historical0.479, not full0.480'],
                no_submission=True,no_sealed_read=True,per_query_sha256=c.sha(HERE/'per_query.csv'),ranking_freeze_sha256=c.sha(HERE/'RANKING_FREEZE.json'))
    c.save(HERE/'RESULTS.json',result)
    cycle=c.read(c.ROOT/'experiments/research_cycle_20261104.json');cycle.update(updated_utc=c.utc(),current_experiment='R63-D',active_process=False,next_action='REVIEW_MATCHED_CONTROL_THEN_ONE_REPRESENTATION_ALTERNATIVE')
    cycle['coordinator']=dict(experiment='R63-D',active=False,single_job_only=True)
    for e in cycle['experiments']:
        if e['id']=='R63-D':e.update(stage='COMPLETE_AUDITED_CONTINUATION_CONTROL',scientific_status=decision)
    c.save(c.ROOT/'experiments/research_cycle_20261104.json',cycle)
    with (c.ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:f.write('\n\n'+c.utc()+' R63-D '+decision+';paired2400,observedpanels,noreserve/submission;remindersPAUSED.\n')
    print(c.json.dumps(dict(decision=decision,primary=primary,external=ext)),flush=True)

if __name__=='__main__':main()
