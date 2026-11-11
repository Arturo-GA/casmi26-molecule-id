import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
R49=HERE.parent/'r49_tims_public_reliability';sys.path.insert(0,str(R49))
from r49_common import read,save,sha,utc,loadz,disk,R10,R27,R32,R34,R35,R36,R46,R47
sys.path.insert(0,str(R46));from panel import metric,summary,contrast
R44=HERE.parent/'r44_multiview_information';R45=HERE.parent/'r45_multiview_replication'

def ranks(x):
    return pd.Series(x).rank(method='average').to_numpy(float)

def main():
    assert not (HERE/'RESULTS.json').exists();disk();start=time.monotonic();save(HERE/'state.json',dict(stage='PROBING_CACHED_MEASUREMENT_UTILITY',active_process=True,pid=os.getpid(),utc=utc()))
    review=read(R49/'COMPLETED_REVIEW.json');assert review['status']=='AUDIT_PASSED' and sha(R49/'RESULTS.json')==review['result_sha256']
    p=loadz(R49/'predictions/public_scores.npz');a=loadz(R49/'inputs/queries.npz');w=loadz(R49/'inputs/view_weights.npz');metrics=loadz(R49/'evaluation/metrics.npz');roster=pd.read_parquet(R49/'inputs/evaluation_roster.parquet');c=pd.read_parquet(R49/'inputs/candidates.parquet')
    f=loadz(R36/'features/development.npz');fp=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r');z=np.load(R47/'predictions/spectral_logits.npy',mmap_mode='r');names=['heldout','refit','long','own_r34'];n=len(roster)
    uniform=np.empty((4,n,4));best=np.empty_like(uniform);upper=np.empty_like(uniform);has_variation=np.empty((4,n),bool);rescues=np.empty((4,n),bool);correlations=np.full((4,n),np.nan);agreement=np.empty((4,n),bool);flat=[];best_sets=[]
    for q,row in enumerate(roster.itertuples(index=False)):
        cl,ch=a['candidate_offsets'][q:q+2];vl,vh=a['view_offsets'][q:q+2];sl,sh=p['spectrum_offsets'][q:q+2];keys,inv=np.unique(c.key.iloc[cl:ch].astype(str).to_numpy(),return_inverse=True);truth=np.flatnonzero(keys==row.key);assert len(truth)==1;truth=int(truth[0]);public=p['per_spectrum'][:,sl:sh].reshape(3,vh-vl,ch-cl)
        src=c.source_candidate_row.iloc[cl:ch].to_numpy(np.int64);bits=np.unpackbits(fp[c.representation_index.iloc[cl:ch].to_numpy(np.int64)],axis=1).astype(float)
        own=np.asarray(z[a['source_weight_position'][vl:vh]],float)@bits.T-16*f['scale'][int(row.outer_index)]*f['penalties'][src,3]
        all_scores=[*public,own];query_best=[]
        for mi,raw in enumerate(all_scores):
            grouped=np.full((vh-vl,len(keys)),-np.inf)
            for j in range(vh-vl):np.maximum.at(grouped[j],inv,raw[j])
            single=np.stack([metric(x,truth) for x in grouped]);avg=np.full(len(keys),-np.inf);np.maximum.at(avg,inv,raw.astype(float).mean(0));u=metric(avg,truth)
            if mi<3:np.testing.assert_allclose(u,metrics['metrics'][mi,metrics['names'].tolist().index('uniform'),q],atol=1e-12,rtol=0)
            b=single.max(0);uniform[mi,q]=u;best[mi,q]=b;upper[mi,q]=np.maximum(u,b);has_variation[mi,q]=np.ptp(single[:,0])>1e-12;rescues[mi,q]=bool(u[1]<1 and b[1]>u[1]+1e-12)
            good=set(np.flatnonzero(single[:,0]>=b[0]-1e-12).tolist());query_best.append(good);agreement[mi,q]=int(np.argmax(w['context'][vl:vh])) in good
            margin=grouped[:,truth]-np.max(np.delete(grouped,truth,axis=1),axis=1);x=ranks(w['context'][vl:vh]);y=ranks(margin)
            if np.std(x)>0 and np.std(y)>0:correlations[mi,q]=float(np.corrcoef(x,y)[0,1])
            flat.append(dict(query_index=q,model=names[mi],view_count=vh-vl,uniform_mrr=float(u[0]),oracle_mrr=float(b[0]),rescuable=bool(rescues[mi,q]),variable=bool(has_variation[mi,q]),preferred_weight_is_best=bool(agreement[mi,q]),margin_rank_correlation=None if np.isnan(correlations[mi,q]) else float(correlations[mi,q])))
        best_sets.append(query_best)
    groups=roster.scaffold_group.to_numpy(dtype=str);reports={}
    for mi,name in enumerate(names):
        variable=has_variation[mi];finite=np.isfinite(correlations[mi]);reports[name]=dict(uniform=summary(uniform[mi]),oracle_single_view=summary(best[mi]),oracle_uniform_or_single_view=summary(upper[mi]),oracle_increment=contrast(upper[mi],uniform[mi],groups),queries_with_different_view_ranks=int(variable.sum()),top1_rescuable_queries=int(rescues[mi].sum()),r46_preferred_view_best_fraction_when_variable=float(agreement[mi,variable].mean()) if variable.any() else None,mean_weight_margin_rank_correlation=float(correlations[mi,finite].mean()) if finite.any() else None,correlation_queries=int(finite.sum()))
    overlap={}
    for mi in range(3):
        use=has_variation[mi]&has_variation[3];overlap[names[mi]+'_versus_own']=dict(queries=int(use.sum()),disjoint_best_views=int(sum(not (best_sets[q][mi]&best_sets[q][3]) for q in np.flatnonzero(use))))
    # Metadata-only feasibility: does not open predictions or sealed identities.
    ident=pd.read_parquet(R32/'data/training_identities.parquet');mol=pd.read_parquet(R10/'cache/public_neural/molecules.parquet');aliases=pd.read_parquet(R27/'sources/structures.parquet',columns=['scorer_key','identity_group']);val=set(mol.loc[mol.split.eq('validation'),'key']);selection=set(mol.loc[mol.split.eq('validation'),'key'].iloc[:1000]);train=set(mol.loc[mol.split.eq('train'),'key']);blocked=set(aliases.loc[aliases.scorer_key.isin(train|selection),'identity_group'].astype(str));keygroups=aliases.groupby('scorer_key').identity_group.agg(lambda x:set(x.astype(str)))
    md=pd.read_parquet(R32/'data/packed_metadata.parquet',columns=['instrument','ce_known']);sources={'fit':R46/'inputs/fit_views.npz'}
    r46prep=read(R46/'prepared.json')
    sources.update({name:ROOT/r46prep['validation'][name]['views'] for name in ('A','B')});eligible={};rosters={}
    for name,path in sources.items():
        views=loadz(path);selected=[]
        for q,identity in enumerate(views['identity_indices']):
            row=ident.iloc[identity];gs=keygroups.get(row.key,set());lo,hi=views['offsets'][q:q+2]
            if row.key not in val or row.key in selection or len(gs)!=1 or str(row.identity_group) not in gs or gs&blocked or hi-lo<2:continue
            records=md.iloc[views['rows'][lo:hi]]
            if not (records.instrument==1).all() or not records.ce_known.astype(bool).all():continue
            selected.append(q)
        chosen=ident.iloc[views['identity_indices'][selected]].copy();chosen['source_query_index']=selected;rosters[name]=chosen
        chosen.to_parquet(HERE/f'{name}_eligible_roster.parquet',index=False);eligible[name]=dict(queries=len(chosen),scaffolds=int(chosen.scaffold_group.nunique()),rare=int(chosen.rare.sum()),spectra=int(np.diff(views['offsets'])[selected].sum()),source_views=path.relative_to(ROOT).as_posix())
    for col in ('key','identity_group','scaffold_group'):
        for other in [roster,rosters['A'],rosters['B']]:assert not set(rosters['fit'][col])&set(other[col])
    primary=reports['heldout'];gate=dict(oracle_room=primary['oracle_increment']['mrr25']['delta']>=.02,rescuable_cases=primary['top1_rescuable_queries']>=20,fit_size=eligible['fit']['queries']>=1024,A_size=eligible['A']['queries']>=100,B_size=eligible['B']['queries']>=100);passed=all(gate.values())
    pd.DataFrame(flat).to_parquet(HERE/'per_query_diagnostic.parquet',index=False)
    paths=[HERE/'PROTOCOL.txt',Path(__file__),R49/'RESULTS.json',R49/'COMPLETED_REVIEW.json',R49/'predictions/public_scores.npz',R49/'inputs/queries.npz',R49/'inputs/view_weights.npz',R49/'inputs/evaluation_roster.parquet',R49/'inputs/candidates.parquet',R35/'catalogue/fingerprints.npy',R47/'predictions/spectral_logits.npy',R36/'features/development.npz',R46/'panel.py',*sources.values()]
    result=dict(utc=utc(),status='TARGET_SCORER_SELECTOR_FEASIBLE' if passed else 'TARGET_SCORER_SELECTOR_GATE_FAILED',reports=reports,view_disagreement=overlap,fit_feasibility=eligible,guards=gate,oracle_is_not_predictor=True,observed_development=True,sealed_read=False,seconds=time.monotonic()-start,source_pins={p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    save(HERE/'RESULTS.json',result);save(HERE/'state.json',dict(utc=utc(),stage='COMPLETE_DIAGNOSTIC_PENDING_REVIEW',active_process=False,pid=None,scientific_status=result['status']));print(json.dumps({k:v for k,v in result.items() if k!='source_pins'},indent=2),flush=True)

if __name__=='__main__':main()
