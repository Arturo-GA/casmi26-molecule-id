"""Inference-only repair: all five arms share the training math backend.

The historical fused backend is replayed separately, with the original guards.
No model weights, candidate sets, endpoints, losses, or metric gates change.
"""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from infere import *
from inferc import score as legacy_score

@torch.no_grad()
def infer_math(data,contract,encoder,heads,tail):
    assert not(E/'SCORE_FREEZE.json').exists();began=time.monotonic();files=[];counts={}
    for h in heads.values():h.eval().requires_grad_(False)
    tail.eval().requires_grad_(False);encoder.eval()
    baseline=r.a.Compatibility(128).cuda()
    baseline.load_state_dict(torch.load(A/'models/global_step2400.pt',map_location='cpu',weights_only=False)['model'])
    baseline.eval().requires_grad_(False)
    prior=r.CandidatePrior(r.a.Compatibility(128).cuda(),torch.tensor(np.load(B/'fit_centroid.npy'),device='cuda'))
    prior.load_state_dict(torch.load(C/'models/prior_65065_step2400.pt',map_location='cpu',weights_only=False)['model'])
    prior.eval().requires_grad_(False)
    models=dict(encoder=encoder,tail=tail,baseline=baseline,prior=prior,**heads)
    digests={k:r.a.old.old.digest_model(h) for k,h in models.items()}
    groups=np.load(A/'inputs/catalogue_groups.npy');mass=np.load(A/'inputs/catalogue_mass.npy')
    sort=np.argsort(mass,kind='stable');masses=mass[sort];fp=np.load(c.R35/'catalogue/fingerprints.npy',mmap_mode='r')
    names=list(ARMS)+['baseline','frozen'];errs=dict(legacy_encoder=0.,legacy_head=0.,legacy_raw=0.,math_vs_legacy_logits=0.,math_vs_legacy_head=0.)
    differences=[]

    def encode_paths(batch,owners,archive):
        torch.backends.mha.set_fastpath_enabled(True)
        fast=r.encode(encoder,batch,contract,owners)
        errs['legacy_encoder']=max(errs['legacy_encoder'],float(abs(fast['logits'][0].cpu().numpy()-archive).max()))
        torch.backends.mha.set_fastpath_enabled(False)
        old,new=dual_features(encoder,tail,batch,contract,owners)
        errs['math_vs_legacy_logits']=max(errs['math_vs_legacy_logits'],float(abs(old['logits'][0].cpu().numpy()-archive).max()))
        return fast,old,new

    def scores(packed,fast,old,new,archive):
        historical,_=legacy_score(packed,fast,archive,{'baseline':baseline})
        current=score_candidates(packed,old,new,old['logits'][0].cpu().numpy(),heads,baseline)
        current['baseline']=current.pop('baseline_replay')
        return historical,current

    def compare_reference(panel,q,old,new,reference,lo,hi):
        errs['legacy_head']=max(errs['legacy_head'],float(abs(old['baseline']-reference['query_65065'][lo:hi]).max(initial=0.)))
        errs['legacy_raw']=max(errs['legacy_raw'],float(abs(old['frozen']-reference['frozen'][lo:hi]).max(initial=0.)))
        diff=float(abs(new['baseline']-reference['query_65065'][lo:hi]).max(initial=0.))
        errs['math_vs_legacy_head']=max(errs['math_vs_legacy_head'],diff)
        a=np.argsort(-new['baseline'],kind='stable');b=np.argsort(-reference['query_65065'][lo:hi],kind='stable')
        differences.append(dict(panel=panel,index=q,max_score_difference=diff,
            top1_changed=bool(len(a) and a[0]!=b[0]),top25_order_changed=not np.array_equal(a[:25],b[:25])))

    pairs=np.load(c.R34/'inputs/development_pairs.npy');obs=loadnpz(c.R35/'inputs/development_observed.npz')
    archive=np.load(c.R63/'transfer/predictions/mass_outer.npy',mmap_mode='r');ref=loadnpz(C/'outer_scores.npz')
    buffers={n:[] for n in names};offsets=[0];allids=[]
    for q,pair in enumerate(pairs):
        assert time.monotonic()-began<5400
        fast,old,new=encode_paths(r.a.old.batch(data,pair[None,:]),np.zeros(2,int),archive[q])
        ix=window(masses,sort,obs['neutral'][q],obs['precursor'][q],20);gi,inverse=np.unique(groups[ix],return_inverse=True)
        historical,current=scores(fp[ix],fast,old,new,archive[q]);lo,hi=ref['offsets'][q:q+2]
        assert np.array_equal(gi,ref['ids'][lo:hi])
        def group(values):
            out={}
            for name,v in values.items():
                g=np.full(len(gi),-np.inf);np.maximum.at(g,inverse,v);assert np.isfinite(g).all();out[name]=g
            return out
        old_scores,new_scores=group(historical),group(current)
        compare_reference('outer',q,old_scores,new_scores,ref,lo,hi)
        for n,v in new_scores.items():buffers[n].append(v)
        allids.append(gi);offsets.append(offsets[-1]+len(gi))
        if q%128==0:state('MATH_REPAIR_OUTER',active_process=True,pid=r.a.os.getpid(),done=q,total=4096,seconds=time.monotonic()-began)
    path=E/'outer_scores.npz';np.savez_compressed(path,ids=np.concatenate(allids),offsets=np.array(offsets),**{n:np.concatenate(v) for n,v in buffers.items()});files.append(path)
    counts['outer']=dict(queries=4096,candidate_rows=offsets[-1])

    x=loadnpz(c.R37/'inputs/spectra.npz');pools=c.read(c.R37/'inputs/candidate_pools.json');efp=np.load(c.R37/'inputs/fingerprints.npy')
    archive=np.load(c.R63/'transfer/predictions/mass_external_query.npy',mmap_mode='r');ref=loadnpz(C/'external_scores.npz')
    fuse,_=public_functions();buffers={n:[] for n in names};orders={n:[] for n in names};offsets=[0]
    for q,pool in enumerate(pools):
        assert time.monotonic()-began<5400
        rows=np.flatnonzero(x['query']==q);fast,old,new=encode_paths(external_batch(x,rows),np.zeros(len(rows),int),archive[q])
        reps=np.array(sorted({j for item in pool['identities'] for j in item['representations']}),int);where={int(j):i for i,j in enumerate(reps)}
        historical,current=scores(efp[reps],fast,old,new,archive[q]);lo,hi=ref['offsets'][q:q+2]
        def group(values):return {n:np.array([max(v[where[j]] for j in item['representations']) for item in pool['identities']]) for n,v in values.items()}
        old_scores,new_scores=group(historical),group(current);compare_reference('external',q,old_scores,new_scores,ref,lo,hi)
        for name,v in new_scores.items():
            buffers[name].append(v);order=fuse(pool,v,'fp',.10);assert order[0]==0;orders[name].append(order)
        offsets.append(offsets[-1]+len(pool['identities']))
        if q%64==0:state('MATH_REPAIR_EXTERNAL',active_process=True,pid=r.a.os.getpid(),done=q,total=512)
    for tag,values in [('external_scores',buffers),('external_orders',orders)]:
        path=E/(tag+'.npz');np.savez_compressed(path,offsets=np.array(offsets),**{n:np.concatenate(v) for n,v in values.items()});files.append(path)
    counts['external']=dict(queries=512,candidate_rows=offsets[-1])

    views=np.load(D/'query_views.npy');over=np.load(D/'query_condition_override.npy');mask=np.load(D/'query_override_mask.npy')
    archive=np.load(D/'query_logits.npy',mmap_mode='r');nviews=(views>=0).sum(1)
    og=np.zeros((len(views),2,320),np.float32);ug=np.zeros_like(og)
    oz=np.zeros_like(archive);uz=np.zeros_like(archive)
    for q,raw in enumerate(views):
        assert time.monotonic()-began<5400
        rows=raw[raw>=0];batch=r.a.old.batch(data,rows[None,:])
        if mask[q]:batch['conditions']=torch.tensor(np.broadcast_to(over[q],(len(rows),6)).copy(),device='cuda')
        fast,old,new=encode_paths(batch,np.zeros(len(rows),int),archive[q])
        og[q,:len(rows)]=old['globals'][0].cpu().numpy();oz[q]=old['logits'][0].cpu().numpy()
        ug[q,:len(rows)]=new['globals'][0].cpu().numpy();uz[q]=new['logits'][0].cpu().numpy()
        if q%256==0:state('MATH_REPAIR_RECIPROCAL',active_process=True,pid=r.a.os.getpid(),done=q,total=len(views))
    cs=loadnpz(D/'cases.npz');packed=np.load(D/'fingerprints.npy')
    query_ids=np.stack([cs['query_a'],cs['query_b']],1).reshape(-1)
    candidates=np.repeat(np.stack([cs['qa'],cs['qb']],1),2,axis=0)
    pair_heads=dict(**heads,baseline=baseline,prior=prior);buffers={n:[] for n in pair_heads};frozen=[]
    for lo in range(0,len(query_ids),64):
        qi=query_ids[lo:lo+64];bits=torch.tensor(np.unpackbits(packed[candidates[lo:lo+64]],axis=-1).astype(np.float32),device='cuda')
        for name,head in pair_heads.items():
            gs,zs=(ug,uz) if name=='pair_unfrozen' else (og,oz)
            contexts=[torch.tensor(np.array(gs[j,:int(nviews[j])],copy=True),device='cuda') for j in qi]
            gm=torch.stack([v.mean(0) for v in contexts]);z=torch.tensor(np.array(zs[qi],copy=True),device='cuda')
            raw=torch.einsum('bd,bkd->bk',z.double(),bits.double());value,_=head(bits,gm,contexts,z,raw)
            buffers[name].append(value.cpu().numpy())
            if name=='ordinary':frozen.append(raw.cpu().numpy())
    score={name:np.concatenate(v).reshape(-1,2,2) for name,v in buffers.items()};score['frozen']=np.concatenate(frozen).reshape(-1,2,2)
    for name in ARMS:score[name+'_swap']=score['baseline']+(score[name]-score['baseline'])[:,::-1,:]
    path=E/'pair_scores.npz';np.savez_compressed(path,**score);files.append(path)
    counts['pairs']=dict(cases=len(cs['pair']),query_contexts=len(views))
    assert errs['legacy_encoder']<2e-4 and errs['legacy_head']<.002 and errs['legacy_raw']<1e-8,errs
    for k,h in models.items():assert r.a.old.old.digest_model(h)==digests[k],k
    assert torch.cuda.max_memory_reserved()/1024**3<=6;c.disk()
    c.save(E/'BACKEND_FULL_AUDIT.json',dict(utc=c.utc(),errors=errs,query_differences=differences,
        no_labels_read=True,all_scientific_arms_same_math_backend=True,historical_guards_unchanged=True,
        models_unchanged=True,scope='Numerical replay only, not new training or checkpoint selection'))
    files.append(E/'BACKEND_FULL_AUDIT.json')
    c.save(E/'SCORE_FREEZE.json',dict(utc=c.utc(),seconds=time.monotonic()-began,files={p.name:c.sha(p) for p in files},counts=counts,
        peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3,pair_design_answer_informed=True,no_reserve_evaluation=True,
        endpoint_fixed=True,alpha=.10,no_alpha_search=True,backend='math_all_arms',repair_freeze_sha256=c.sha(E/'REPAIR_FREEZE.json'),
        numerical_replay=errs,baseline_recomputed_same_weights=True))

