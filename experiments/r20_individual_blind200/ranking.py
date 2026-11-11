"""Label-free scoring and ranking shared by development calibration and freezing."""
from common import *
CFG=read(HERE/'technical_config.json');SEEDS=(8601,8602,8603)
def ordered(smiles,values,mid):
    return sorted(range(len(smiles)),key=lambda i:(-float(values[i]),h('20102:'+mid+':'+smiles[i])))
def rank_scores(scores):return 1+np.searchsorted(np.sort(-scores),-scores,side='left')
def blend(cov,exact,alpha):return (1-alpha)*cov+alpha*exact
def fuse(neural,chemical,weight):
    return (1-weight)/(CFG['ranking']['rrf_k']+rank_scores(neural))+weight/(CFG['ranking']['rrf_k']+rank_scores(chemical))
def load_arm(arm,ret,exact):
    work=HERE/arm;folder=work/'r10_features';panel=read(folder/'panel.json');mols=read(folder/'molecules.json');pools=read(work/'all_candidate_pools.json')
    with np.load(folder/'arrays.npz') as z:a={k:z[k] for k in ('spectra','view_valid','offsets','cand_ids')}
    with np.load(work/'frozen_scores.npz') as z:neural=z['scores'];assert np.array_equal(z['offsets'],a['offsets']) and np.array_equal(z['cids'],a['cand_ids'])
    h1=np.load(folder/'one_hits.npy');h2=np.load(folder/'two_hits.npy');phase=np.load(folder/'phase.npy',mmap_mode='r')
    policy='R0' if arm=='original' else read(HERE/'retrieval_choice.json')['chosen'];result={};maxdrift=0.;checks=0
    for i,rr in enumerate(panel):
        mid=rr['molecule_id'];lo,hi=a['offsets'][i:i+2];ss=[mols[j]['smiles'] for j in a['cand_ids'][lo:hi]];assert ss==pools[mid]
        one=np.unpackbits(h1[lo:hi],axis=-1).astype(float);two=np.unpackbits(h2[lo:hi],axis=-1).astype(float)
        it=a['spectra'][i,:,:,2].astype(np.float64)**2;it/=np.maximum(1e-12,it.sum(-1,keepdims=True));valid=a['view_valid'][i]
        cov=((one+.6*two)*it[None,:,:]).sum(-1)[:,valid].mean(-1)
        old=(phase[lo:hi,:,0]+.6*phase[lo:hi,:,1])[:,valid].mean(-1);maxdrift=max(maxdrift,float(np.max(np.abs(old-cov))));assert np.max(np.abs(old-cov))<2e-7
        ex=np.array([exact[mid][s]['score'] if exact[mid][s]['score'] is not None else cov[j] for j,s in enumerate(ss)])
        records={c['smiles']:c for c in ret[mid]['policies'][policy]['candidates']};mass=np.array([-records[s]['mass_error_ppm'] for s in ss])
        rare=np.array([bool(elements(mols[j]['formula'])&TARGET) for j in a['cand_ids'][lo:hi]])
        rng=np.random.default_rng(int(h('20177:'+mid)[:16],16));perm=rng.permutation(len(ss));permuted=ex[perm]
        result[mid]=dict(smiles=ss,coverage=cov,exact=ex,permuted=permuted,mass=mass,neural=neural[:,lo:hi],rare=rare,supported=np.array([mols[j]['supported'] for j in a['cand_ids'][lo:hi]]))
        for values in (cov,ex,mass,*neural[:,lo:hi]):
            ranking=[ss[j] for j in ordered(ss,values,mid)];rev=np.arange(len(ss))[::-1]
            assert ranking==[ss[rev[j]] for j in ordered([ss[j] for j in rev],values[rev],mid)];checks+=1
    for mid,ss in pools.items():
        if not ss:result[mid]=dict(smiles=[],coverage=np.array([]),exact=np.array([]),permuted=np.array([]),mass=np.array([]),neural=np.zeros((3,0)),rare=np.array([],bool),supported=np.array([],bool))
    assert len(result)==200
    return result,dict(status='PASS',arm=arm,queries=len(result),nonempty=len(panel),candidate_rows=int(a['offsets'][-1]),physical_recalculation_max_drift=maxdrift,ranking_permutation_checks=checks,unsupported_candidate_rows=sum(int((~r['supported']).sum()) for r in result.values()),labels_read=False)
def rankings_for(mid,r,alpha,weight):
    ss=r['smiles'];cov=r['coverage'];ex=r['exact'];chem=blend(cov,ex,alpha)
    scores={'coverage':cov,'mass':r['mass'],'exact_only':ex,'exact_blend':chem,'permuted_blend':blend(cov,r['permuted'],alpha)}
    for j,seed in enumerate(SEEDS):scores[f'R13_{seed}']=r['neural'][j];scores[f'fused_{seed}']=fuse(r['neural'][j],chem,weight)
    result={name:[ss[j] for j in ordered(ss,v,mid)[:25]] for name,v in scores.items()}
    result['rare_prior']=[ss[j] for j in ordered(ss,cov,mid) if r['rare'][j]][:25]
    return result
