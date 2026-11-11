"""Join observed-development answers only AFTER all label-free rankings are frozen."""
from r35_common import *
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.append(str(PROBE))
from metrics import bootstrap_delta

METRICS=('mrr25','top1','top3','recall25','recall100','recall1000','operational_top1')

def evaluate(scores,ids,truth):
    out=np.zeros(7,float);hit=np.flatnonzero(ids==truth)
    if not len(hit):return out,0
    assert len(hit)==1
    at=int(hit[0]);true=float(scores[at])
    greater=int((scores>true+1e-6).sum());ties=int((abs(scores-true)<=1e-6).sum());assert ties>0
    ranks=np.arange(greater+1,greater+ties+1,dtype=float)
    out[:]=[np.where(ranks<=25,1/ranks,0).mean(),(ranks==1).mean(),(ranks<=3).mean(),
            (ranks<=25).mean(),(ranks<=100).mean(),(ranks<=1000).mean(),float(at==0)]
    return out,at+1

def summary(array,mask=None):
    if mask is not None:array=array[mask]
    return dict(n=len(array),**{name:float(array[:,j].mean()) if len(array) else None for j,name in enumerate(METRICS)})

def load_evaluate(path,true_ids):
    b=np.load(path,allow_pickle=False);offsets=b['offsets'];ids=b['ids'];scores=b['scores']
    assert len(offsets)==len(true_ids)+1 and offsets[0]==0 and offsets[-1]==len(ids)==len(scores)
    assert np.isfinite(scores).all() and np.all(np.diff(offsets)>=0)
    values=[];ranks=[];pool=[]
    for q,truth in enumerate(true_ids):
        lo,hi=offsets[q:q+2];ii=ids[lo:hi];ss=scores[lo:hi]
        assert len(np.unique(ii))==len(ii) and np.all(np.diff(ss)<=1e-10)
        v,r=evaluate(ss,ii,int(truth));values.append(v);ranks.append(r);pool.append(hi-lo)
    return np.asarray(values),np.asarray(ranks),np.asarray(pool),b

def calibration(x,y,xd,yd,pool):
    if len(np.unique(y))<2:return dict(status='NOT_FIT_SINGLE_CLASS_INTERNAL')
    scale=StandardScaler();xx=scale.fit_transform(x)
    clf=LogisticRegression(C=1.0,random_state=SEED,max_iter=2000,solver='lbfgs');clf.fit(xx,y)
    assert int(clf.n_iter_.max())<2000,'Calibration solver did not converge'
    pred=clf.predict_proba(scale.transform(xd))[:,1]
    # Empty retrieval cannot produce a correct top1. This deterministic rule uses no labels.
    pred[pool==0]=0.
    ece=0.;bins=[]
    edges=np.linspace(0,1,11)
    for low,high in zip(edges[:-1],edges[1:]):
        m=(pred>=low)&((pred<high) if high<.99999 else (pred<=1))
        if m.any():
            accuracy=float(yd[m].mean());confidence=float(pred[m].mean());ece+=m.mean()*abs(accuracy-confidence)
            bins.append(dict(low=float(low),high=float(high),n=int(m.sum()),accuracy=accuracy,confidence=confidence))
    return dict(status='CALIBRATED_INTERNAL_EVALUATED_OBSERVED_DEVELOPMENT',brier=float(((pred-yd)**2).mean()),ece10=float(ece),bins=bins,
        thresholds={str(t):dict(n=int((pred>=t).sum()),coverage=float((pred>=t).mean()),accuracy=float(yd[pred>=t].mean()) if (pred>=t).any() else None) for t in (.5,.7,.9)},
        coefficients=clf.coef_.tolist(),intercept=clf.intercept_.tolist(),scale_mean=scale.mean_.tolist(),scale_std=scale.scale_.tolist(),
        score='deterministic operational top1, with key tie-break; distinct from tie-expected Top1',
        selection_exposure='Internal labels selected R34 checkpoints; R33 pretraining saw these identities; not independent confirmation'),pred

def main():
    start=time.monotonic();manifest=read(HERE/'ranking/manifest.json')
    assert manifest['status']=='RANKINGS_FROZEN_BEFORE_LABEL_JOIN'
    for name,digest in manifest['files'].items():assert sha(HERE/name)==digest,name
    save(HERE/'checks/label_join_started.json',dict(utc=utc(),rank_manifest_sha256=sha(HERE/'ranking/manifest.json'),all_rank_files_verified=True))
    state('ANALYZING_OBSERVED_DEVELOPMENT',active_process=True,pid=os.getpid())
    identity_keys=read(HERE/'ranking/identity_keys.json');key2id={k:i for i,k in enumerate(identity_keys)}
    table=pd.read_parquet(HERE/'catalogue/representations.parquet',columns=['key','source'])
    memberships={'union':set(table.key),'coconut':set(table.loc[(table.source&2)!=0,'key'])}
    meta=pd.read_parquet(R32/'data/training_identities.parquet')
    owner=np.load(R32/'data/molecule.npy',mmap_mode='r')
    rosters={};truth={};coverage={};evaluations={};calibrators={}
    out=HERE/'results';out.mkdir(parents=True,exist_ok=True)
    close=read(R32/'data/development_close_neighbors.json')
    results={}
    for panel in ('internal','development'):
        ids=np.load(R34/f'inputs/{panel}_ids.npy');pairs=np.load(R34/f'inputs/{panel}_pairs.npy')
        assert np.array_equal(owner[pairs[:,0]],ids) and np.array_equal(owner[pairs[:,1]],ids)
        roster=meta.iloc[ids].reset_index(drop=True);rosters[panel]=roster
        assert len(roster)==4096 and roster.key.is_unique
        truth[panel]=np.array([key2id.get(k,-1) for k in roster.key],np.int64)
        coverage[panel]={c:roster.key.isin(memberships[c]).to_numpy() for c in CATALOGS}
        groups=roster.scaffold_group.to_numpy();results[panel]={}
        for cat in CATALOGS:
            results[panel][cat]={}
            for ppm in PPMS:
                entry=dict(catalog_coverage=int(coverage[panel][cat].sum()),queries=len(roster),arms={})
                for a in ARMS:
                    path=HERE/f'ranking/{panel}_{cat}_{ppm}_{a}.npz'
                    v,r,pool,b=load_evaluate(path,truth[panel]);present=r>0
                    assert not np.any(present & ~coverage[panel][cat]),'Window member absent from whole catalogue'
                    evaluations[panel,cat,ppm,a]=(v,r,pool,np.asarray(b['confidence']))
                    detail=dict(unconditional=summary(v),conditional_window=summary(v,present),
                        catalog_absent=int((~coverage[panel][cat]).sum()),catalog_present_outside_window=int((coverage[panel][cat]&~present).sum()),
                        in_window=int(present.sum()),in_window_beyond25=int((present&(r>25)).sum()),
                        answer_not_first_given_window=int((r>1).sum()),empty_pools=int((pool==0).sum()),median_candidates=float(np.median(pool)))
                    if panel=='development':
                        masks={'rare':roster.rare.to_numpy(bool),'common':~roster.rare.to_numpy(bool),
                          'close':np.array([bool(close.get(str(int(i)),[])) for i in roster.molecule_index]),
                          'catalog_present':coverage[panel][cat],'multi_candidate':pool>=2,
                          'pool_2_25':(pool>=2)&(pool<=25),'pool_26_100':(pool>25)&(pool<=100),'pool_over100':pool>100}
                        for source in ['enveda-180','gnps','riken','mona','massbank']:
                            masks['source_membership_'+source]=roster.libs.astype(str).str.contains(source,regex=False).to_numpy()
                        detail['strata']={name:summary(v,mask) for name,mask in masks.items()}
                    entry['arms'][a]=detail
                    np.savez_compressed(out/f'{panel}_{cat}_{ppm}_{a}_per_query.npz',metrics=v,operational_rank=r,pool_size=pool)
                if panel=='development' and ppm==20:
                    base=evaluations[panel,cat,ppm,'pretrained'][0]
                    entry['pretrained_paired_deltas']={}
                    for rival in ('scratch','acquisition','frequency_prior','mass_only'):
                        alt=evaluations[panel,cat,ppm,rival][0];delta=base-alt
                        entry['pretrained_paired_deltas'][rival]={name:dict(delta=float(delta[:,j].mean()),ci95=bootstrap_delta(delta[:,j],groups,seed=SEED,n=5000)) for j,name in [(0,'mrr25'),(1,'top1'),(3,'recall25')]}
                results[panel][cat][str(ppm)]=entry
        log('ANALYZED_PANEL',panel=panel)
    for cat in CATALOGS:
        calibrators[cat]={}
        for arm in ARMS:
            vi,ri,pi,xi=evaluations['internal',cat,20,arm];vd,rd,pd_,xd=evaluations['development',cat,20,arm]
            cal=calibration(xi,vi[:,6],xd,vd[:,6],pd_)
            if isinstance(cal,tuple):
                result,prob=cal;np.save(out/f'calibration_{cat}_{arm}.npy',prob);calibrators[cat][arm]=result
            else:calibrators[cat][arm]=cal
    # Diagnose whether wrong leaders are same-formula isomers only AFTER ranking.
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    full_table=pd.read_parquet(HERE/'catalogue/representations.parquet',columns=['key','smiles'])
    representatives=full_table.drop_duplicates('key').set_index('key').smiles.to_dict()
    formulas={};formula_errors={}
    for cat in CATALOGS:
        formula_errors[cat]={}
        for arm in ARMS[:3]:
            b=np.load(HERE/f'ranking/development_{cat}_20_{arm}.npz');wrong=0;same=0;window_wrong=0;window_same=0
            for q,key in enumerate(rosters['development'].key):
                lo,hi=b['offsets'][q:q+2]
                if lo==hi:continue
                winner=identity_keys[int(b['ids'][lo])]
                if winner==key:continue
                wrong+=1
                if winner not in formulas:formulas[winner]=rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(representatives[winner]))
                match=formulas[winner]==str(rosters['development'].iloc[q]['formula']);same+=int(match)
                if evaluations['development',cat,20,arm][1][q]>0:window_wrong+=1;window_same+=int(match)
            formula_errors[cat][arm]=dict(wrong_operational_leaders=wrong,same_formula_as_truth=same,
                answer_in_window_wrong_leaders=window_wrong,answer_in_window_same_formula=window_same,
                note='Diagnostic after predictions; formula of first public representative of metric key; not an input or reranker')
    permutation=np.load(PROBE/'inputs/development_permutation.npy');swapped=permutation!=np.arange(len(permutation));controls={}
    groups=rosters['development'].scaffold_group.to_numpy()
    for arm in ARMS[:3]:
        v,r,pool,b=load_evaluate(HERE/f'ranking/development_union_20_{arm}_swapped.npz',truth['development'])
        real=evaluations['development','union',20,arm][0];delta=real[swapped,0]-v[swapped,0]
        controls[arm]=dict(queries=int(swapped.sum()),original=summary(real,swapped),swapped=summary(v,swapped),
            delta_mrr25=float(delta.mean()),ci95=bootstrap_delta(delta,groups[swapped],seed=SEED,n=5000))
        np.savez_compressed(out/f'development_union_20_{arm}_swapped_per_query.npz',metrics=v,operational_rank=r,pool_size=pool)
    main=results['development']['union']['20'];delta=main['pretrained_paired_deltas'];coverage_main=main['arms']['pretrained']['in_window']/4096
    positive=(delta['scratch']['mrr25']['ci95'][0]>0 and delta['acquisition']['mrr25']['ci95'][0]>0 and coverage_main>=.6)
    result=dict(status='COMPLETE_PENDING_INDEPENDENT_AUDIT',utc=utc(),seconds=time.monotonic()-start,panels=results,
        calibrators=calibrators,swapped_controls=controls,formula_error_diagnostics=formula_errors,development_only_gate=bool(positive),confirmation_access=False,
        limitations=['Observed development, not independent confirmation','Whole public train catalogue contains query structures by provenance',
          'R32 panel previously filtered precursor error <=20ppm','Fixed two spectrum views and limited neutral monomer domain',
          'R33 had extra pretraining compute and saw internal selection identities','No PubChem, de novo reconstruction, strong-base comparison or Kaggle score',
          'No independent audit yet; inspect rankings and errors before adopting'])
    save(HERE/'RESULTS.json',result)
    lines=['R35 — terminado, pendiente de auditoria independiente','',
      'Recuperacion por precursor/aducto observados; sin formula gold ni insercion por consulta.',
      'Panel observado de desarrollo:4096. Catalogo publico train+COCONUT,20ppm. No score Kaggle.','']
    for a in ARMS:
        d=main['arms'][a];s=d['unconditional']
        lines.append(f"{a}: MRR25={s['mrr25']:.6f}; Top1={s['top1']:.4%}; Top3={s['top3']:.4%}; Recall25={s['recall25']:.4%}; Recall100={s['recall100']:.4%}; Recall1000={s['recall1000']:.4%}; en ventana={d['in_window']}/4096")
    lines+=['',f"DeltaMRR pretrained-scratch: {delta['scratch']['mrr25']}",
      'No interpretar como mejora sobre la base0.479 ni como confirmacion de medalla.',
      'COCONUT solo, cobertura/ausencias, sensibilidades10/30ppm y calibracion: RESULTS.json.',
      'No se abrio reserva, se reentreno, se uso GPU nueva ni se envio a Kaggle.']
    (HERE/'RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    state('COMPLETE_PENDING_INDEPENDENT_AUDIT',active_process=False,completed_utc=utc(),results_sha256=sha(HERE/'RESULTS.json'))
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:
        f.write('\n\n'+utc()+' R35 FINISHED_PENDING_AUDIT: public train+COCONUT, precursor/adduct-only retrieval; frozen R34 logits, no new training. Results in experiments/r35_open_retrieval/RESULTS.json. Observed development only; no sealed access, Kaggle submission or strong-base claim.\n')
    log('R35_COMPLETE_PENDING_AUDIT',development_gate=bool(positive))

if __name__=='__main__':main()
