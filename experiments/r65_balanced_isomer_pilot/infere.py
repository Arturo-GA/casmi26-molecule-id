import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtimee import *
from pure65 import window,public_functions
from transfer_run import external_batch

def loadnpz(p):
    with np.load(p) as z:return {k:z[k] for k in z.files}

@torch.no_grad()
def dual_features(encoder,tail,batch,contract,owners):
    prefix,rep,z=prefix_forward(encoder,batch,contract)
    x,padding=padded(prefix);ur,uz=tail(x,padding,contract)
    return features(rep,z,owners),features(ur,uz,owners)

@torch.no_grad()
def score_candidates(packed,original,updated,original_z,heads,baseline):
    names=list(ARMS)+['baseline_replay'];buffers={n:[] for n in names};buffers['frozen']=[]
    old_z=np.asarray(original_z,float);new_z=np.asarray(updated['logits'][0].cpu().numpy(),float)
    for lo in range(0,len(packed),64):
        bits=np.unpackbits(np.asarray(packed[lo:lo+64]),axis=1).astype(np.float32)
        fp=torch.tensor(bits[None,:],device='cuda');old_base=bits.astype(float)@old_z
        buffers['frozen'].append(old_base)
        for name in names:
            source=updated if name=='pair_unfrozen' else original
            zz=new_z if name=='pair_unfrozen' else old_z
            base=bits.astype(float)@zz if name=='pair_unfrozen' else old_base
            tensor_z=torch.tensor(zz[None,:],device='cuda',dtype=torch.float32)
            h=baseline if name=='baseline_replay' else heads[name]
            value,_=h(fp,source['global_mean'],source['globals'],tensor_z,torch.tensor(base[None,:],device='cuda'))
            assert torch.isfinite(value).all();buffers[name].append(value[0].cpu().numpy())
    return {k:np.concatenate(v) if v else np.array([],float) for k,v in buffers.items()}

@torch.no_grad()
def infer(data,contract,encoder,heads,tail):
    assert not(E/'SCORE_FREEZE.json').exists();began=time.monotonic();files=[];counts={}
    for h in heads.values():h.eval().requires_grad_(False)
    tail.eval().requires_grad_(False);encoder.eval()
    baseline=r.a.Compatibility(128).cuda()
    baseline.load_state_dict(torch.load(A/'models/global_step2400.pt',map_location='cpu',weights_only=False)['model']);baseline.eval().requires_grad_(False)
    original_head_digest=r.a.old.old.digest_model(baseline)
    groups=np.load(A/'inputs/catalogue_groups.npy');mass=np.load(A/'inputs/catalogue_mass.npy');sort=np.argsort(mass,kind='stable');masses=mass[sort]
    fp=np.load(c.R35/'catalogue/fingerprints.npy',mmap_mode='r')
    pairs=np.load(c.R34/'inputs/development_pairs.npy');obs=loadnpz(c.R35/'inputs/development_observed.npz')
    archive=np.load(c.R63/'transfer/predictions/mass_outer.npy',mmap_mode='r');ref=loadnpz(C/'outer_scores.npz')
    buffers={n:[] for n in list(ARMS)+['baseline','frozen']};offsets=[0];allids=[];base_error=head_error=encoder_error=0.
    for q,pair in enumerate(pairs):
        assert time.monotonic()-began<5400
        batch=r.a.old.batch(data,pair[None,:]);old,new=dual_features(encoder,tail,batch,contract,np.zeros(2,int))
        encoder_error=max(encoder_error,float(np.max(abs(old['logits'][0].cpu().numpy()-archive[q]))))
        ix=window(masses,sort,obs['neutral'][q],obs['precursor'][q],20);gi,inverse=np.unique(groups[ix],return_inverse=True)
        values=score_candidates(fp[ix],old,new,archive[q],heads,baseline);lo,hi=ref['offsets'][q:q+2]
        assert np.array_equal(gi,ref['ids'][lo:hi]);buffers['baseline'].append(ref['query_65065'][lo:hi])
        for name,v in values.items():
            grouped=np.full(len(gi),-np.inf);np.maximum.at(grouped,inverse,v)
            assert np.isfinite(grouped).all()
            if name=='baseline_replay':
                if len(gi):head_error=max(head_error,float(np.max(abs(grouped-ref['query_65065'][lo:hi]))))
            else:buffers[name].append(grouped)
            if name=='frozen' and len(gi):base_error=max(base_error,float(np.max(abs(grouped-ref['frozen'][lo:hi]))))
        allids.append(gi);offsets.append(offsets[-1]+len(gi))
        if q%128==0:state('INFERENCE_OUTER',active_process=True,pid=r.a.os.getpid(),done=q,total=4096,seconds=time.monotonic()-began)
    path=E/'outer_scores.npz';np.savez_compressed(path,ids=np.concatenate(allids),offsets=np.array(offsets),**{n:np.concatenate(v) for n,v in buffers.items()});files.append(path)
    counts['outer']=dict(queries=4096,candidate_rows=offsets[-1])
    # Historical R10 component/fusion; exact original support policy and alpha.
    x=loadnpz(c.R37/'inputs/spectra.npz');pools=c.read(c.R37/'inputs/candidate_pools.json');efp=np.load(c.R37/'inputs/fingerprints.npy')
    archive=np.load(c.R63/'transfer/predictions/mass_external_query.npy',mmap_mode='r');ref=loadnpz(C/'external_scores.npz');ranks=loadnpz(C/'external_orders.npz')
    fuse,_=public_functions();names=list(ARMS)+['baseline','frozen'];buffers={n:[] for n in names};orders={n:[] for n in names};offsets=[0]
    for q,pool in enumerate(pools):
        assert time.monotonic()-began<5400
        rows=np.flatnonzero(x['query']==q);old,new=dual_features(encoder,tail,external_batch(x,rows),contract,np.zeros(len(rows),int))
        encoder_error=max(encoder_error,float(np.max(abs(old['logits'][0].cpu().numpy()-archive[q]))))
        reps=np.array(sorted({j for item in pool['identities'] for j in item['representations']}),int);where={int(j):i for i,j in enumerate(reps)}
        values=score_candidates(efp[reps],old,new,archive[q],heads,baseline);lo,hi=ref['offsets'][q:q+2]
        buffers['baseline'].append(ref['query_65065'][lo:hi]);orders['baseline'].append(ranks['query_65065'][lo:hi])
        for name,v in values.items():
            val=np.array([max(v[where[j]] for j in item['representations']) for item in pool['identities']])
            if name=='baseline_replay':head_error=max(head_error,float(np.max(abs(val-ref['query_65065'][lo:hi]))));continue
            buffers[name].append(val);order=fuse(pool,val,'fp',.10);assert order[0]==0;orders[name].append(order)
            if name=='frozen':base_error=max(base_error,float(np.max(abs(val-ref['frozen'][lo:hi]))))
        offsets.append(offsets[-1]+len(pool['identities']))
        if q%64==0:state('INFERENCE_EXTERNAL',active_process=True,pid=r.a.os.getpid(),done=q,total=512)
    for tag,values in [('external_scores',buffers),('external_orders',orders)]:
        path=E/(tag+'.npz');np.savez_compressed(path,offsets=np.array(offsets),**{n:np.concatenate(v) for n,v in values.items()});files.append(path)
    counts['external']=dict(queries=512,candidate_rows=offsets[-1])
    # Frozen R65-D reciprocal cases; retain reference Q65065 exactly.
    views=np.load(D/'query_views.npy');override=np.load(D/'query_condition_override.npy');mask=np.load(D/'query_override_mask.npy')
    oldg=np.load(D/'query_globals.npy',mmap_mode='r');oldz=np.load(D/'query_logits.npy',mmap_mode='r')
    ug=np.zeros_like(oldg);uz=np.zeros_like(oldz);nviews=(views>=0).sum(1)
    for q,raw in enumerate(views):
        assert time.monotonic()-began<5400
        rows=raw[raw>=0];batch=r.a.old.batch(data,rows[None,:])
        if mask[q]:batch['conditions']=torch.tensor(np.broadcast_to(override[q],(len(rows),6)).copy(),device='cuda')
        old,new=dual_features(encoder,tail,batch,contract,np.zeros(len(rows),int))
        encoder_error=max(encoder_error,float(np.max(abs(old['logits'][0].cpu().numpy()-oldz[q]))))
        ug[q,:len(rows)]=new['globals'][0].cpu().numpy();uz[q]=new['logits'][0].cpu().numpy()
        if q%256==0:state('INFERENCE_RECIPROCAL',active_process=True,pid=r.a.os.getpid(),done=q,total=len(views))
    cs=loadnpz(D/'cases.npz');packed=np.load(D/'fingerprints.npy');query_ids=np.stack([cs['query_a'],cs['query_b']],1).reshape(-1)
    candidates=np.repeat(np.stack([cs['qa'],cs['qb']],1),2,axis=0);buffers={n:[] for n in ARMS};frozen=[]
    for lo in range(0,len(query_ids),64):
        qi=query_ids[lo:lo+64];cand=candidates[lo:lo+64]
        bits=torch.tensor(np.unpackbits(packed[cand],axis=-1).astype(np.float32),device='cuda')
        for name,head in heads.items():
            gs=ug if name=='pair_unfrozen' else oldg;zs=uz if name=='pair_unfrozen' else oldz
            contexts=[torch.tensor(np.array(gs[j,:int(nviews[j])],copy=True),device='cuda') for j in qi]
            gm=torch.stack([v.mean(0) for v in contexts]);z=torch.tensor(np.array(zs[qi],copy=True),device='cuda')
            base=torch.einsum('bd,bkd->bk',z.double(),bits.double());value,_=head(bits,gm,contexts,z,base)
            buffers[name].append(value.cpu().numpy())
            if name=='ordinary':frozen.append(base.cpu().numpy())
    reference=loadnpz(D/'scores.npz');score={name:np.concatenate(v).reshape(-1,2,2) for name,v in buffers.items()}
    f=np.concatenate(frozen).reshape(-1,2,2);base_error=max(base_error,float(np.max(abs(f-reference['frozen']))))
    score.update(frozen=reference['frozen'],baseline=reference['query_65065'],prior=reference['prior_65065'])
    for name in ARMS:score[name+'_swap']=score['baseline']+(score[name]-score['baseline'])[:,::-1,:]
    path=E/'pair_scores.npz';np.savez_compressed(path,**score);files.append(path)
    counts['pairs']=dict(cases=len(cs['pair']),query_contexts=len(views))
    assert encoder_error<2e-4 and head_error<.002 and base_error<1e-8,(encoder_error,head_error,base_error)
    assert r.a.old.old.digest_model(baseline)==original_head_digest
    assert torch.cuda.max_memory_reserved()/1024**3<=6;c.disk()
    c.save(E/'SCORE_FREEZE.json',dict(utc=c.utc(),seconds=time.monotonic()-began,files={p.name:c.sha(p) for p in files},
        counts=counts,encoder_replay_error=encoder_error,initial_head_score_replay_error=head_error,baseline_score_replay_error=base_error,
        peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3,pair_design_answer_informed=True,no_reserve_evaluation=True,
        endpoint_fixed=True,alpha=.10,no_alpha_search=True))
