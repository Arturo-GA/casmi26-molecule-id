"""Same math backend and candidate pools; two new tails, frozen P reused."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtimef import *
from pure65 import window,public_functions
from transfer_run import external_batch
from inferc import score as score_one

def npz(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}

@torch.no_grad()
def encode_all(encoder,tails,batch,contract,owners):
    prefix,rep,z=e.prefix_forward(encoder,batch,contract);x,padding=e.padded(prefix)
    out={'baseline':e.features(rep,z,owners)}
    for name,tail in tails.items():
        rr,zz=tail(x,padding,contract);out[name]=e.features(rr,zz,owners)
    return out

@torch.no_grad()
def packed_scores(packed,features,heads,teacher):
    out={}
    for name,head in dict(baseline=teacher,**heads).items():
        f=features[name];values,_=score_one(packed,f,f['logits'][0].cpu().numpy(),{name:head})
        out[name]=values[name]
        if name=='baseline':out['frozen']=values['frozen']
    return out

@torch.no_grad()
def infer(data,contract,encoder,teacher,heads,tails):
    assert not(R/'SCORE_FREEZE.json').exists();started=time.monotonic();files=[];counts={};errors=dict(baseline=0.,raw=0.)
    models=dict(encoder=encoder,teacher=teacher,**heads,**{n+'_tail':t for n,t in tails.items()})
    for model in models.values():model.eval().requires_grad_(False)
    digests={n:e.r.a.old.old.digest_model(m) for n,m in models.items()};assert not torch.backends.mha.get_fastpath_enabled()
    fp=np.load(c.R35/'catalogue/fingerprints.npy',mmap_mode='r');groups=np.load(A/'inputs/catalogue_groups.npy')
    mass=np.load(A/'inputs/catalogue_mass.npy');order=np.argsort(mass,kind='stable');masses=mass[order]
    pairs=np.load(c.R34/'inputs/development_pairs.npy');obs=npz(c.R35/'inputs/development_observed.npz');ref=npz(E/'outer_scores.npz')
    buffers={n:[] for n in NEW_ARMS};ids=[];offsets=[0]
    for q,rows in enumerate(pairs):
        assert time.monotonic()-started<5400
        f=encode_all(encoder,tails,e.r.a.old.batch(data,rows[None,:]),contract,np.zeros(2,int))
        ix=window(masses,order,obs['neutral'][q],obs['precursor'][q],20);gi,inv=np.unique(groups[ix],return_inverse=True)
        values=packed_scores(fp[ix],f,heads,teacher);lo,hi=ref['offsets'][q:q+2];assert np.array_equal(gi,ref['ids'][lo:hi])
        for name,v in values.items():
            grouped=np.full(len(gi),-np.inf);np.maximum.at(grouped,inv,v);assert np.isfinite(grouped).all()
            if name in NEW_ARMS:buffers[name].append(grouped)
            else:
                field='baseline' if name=='baseline' else 'raw'
                errors[field]=max(errors[field],float(abs(grouped-ref[name][lo:hi]).max(initial=0.)))
        ids.append(gi);offsets.append(offsets[-1]+len(gi))
        if q%128==0:state('INFERENCE_OUTER',active_process=True,pid=e.r.a.os.getpid(),done=q,total=4096,seconds=time.monotonic()-started)
    path=R/'outer_scores.npz';np.savez_compressed(path,ids=np.concatenate(ids),offsets=np.array(offsets),
        **{n:np.concatenate(v) for n,v in buffers.items()},pair_only=ref['pair_unfrozen'],baseline=ref['baseline'],frozen=ref['frozen']);files.append(path)
    counts['outer']=dict(queries=4096,candidate_rows=offsets[-1])
    x=npz(c.R37/'inputs/spectra.npz');pools=c.read(c.R37/'inputs/candidate_pools.json');efp=np.load(c.R37/'inputs/fingerprints.npy')
    ref=npz(E/'external_scores.npz');ref_orders=npz(E/'external_orders.npz');fuse,_=public_functions()
    buffers={n:[] for n in NEW_ARMS};orders={n:[] for n in NEW_ARMS};offsets=[0]
    for q,pool in enumerate(pools):
        assert time.monotonic()-started<5400
        rows=np.flatnonzero(x['query']==q);f=encode_all(encoder,tails,external_batch(x,rows),contract,np.zeros(len(rows),int))
        reps=np.array(sorted({j for item in pool['identities'] for j in item['representations']}),int);where={int(j):i for i,j in enumerate(reps)}
        values=packed_scores(efp[reps],f,heads,teacher);lo,hi=ref['offsets'][q:q+2]
        for name,v in values.items():
            val=np.array([max(v[where[j]] for j in item['representations']) for item in pool['identities']])
            if name in NEW_ARMS:
                buffers[name].append(val);rank=fuse(pool,val,'fp',.10);assert rank[0]==0;orders[name].append(rank)
            else:
                field='baseline' if name=='baseline' else 'raw';errors[field]=max(errors[field],float(abs(val-ref[name][lo:hi]).max(initial=0.)))
        offsets.append(offsets[-1]+len(pool['identities']))
        if q%64==0:state('INFERENCE_EXTERNAL',active_process=True,pid=e.r.a.os.getpid(),done=q,total=512)
    for tag,values,old in [('external_scores',buffers,ref),('external_orders',orders,ref_orders)]:
        path=R/(tag+'.npz');np.savez_compressed(path,offsets=np.array(offsets),**{n:np.concatenate(v) for n,v in values.items()},
            pair_only=old['pair_unfrozen'],baseline=old['baseline'],frozen=old['frozen']);files.append(path)
    counts['external']=dict(queries=512,candidate_rows=offsets[-1])
    views=np.load(D/'query_views.npy');over=np.load(D/'query_condition_override.npy');mask=np.load(D/'query_override_mask.npy');nviews=(views>=0).sum(1)
    names=('baseline',)+NEW_ARMS
    g={n:np.zeros((len(views),2,320),np.float32) for n in names};z={n:np.zeros((len(views),4096),np.float32) for n in names}
    for q,raw in enumerate(views):
        assert time.monotonic()-started<5400
        rows=raw[raw>=0];batch=e.r.a.old.batch(data,rows[None,:])
        if mask[q]:batch['conditions']=torch.tensor(np.broadcast_to(over[q],(len(rows),6)).copy(),device='cuda')
        f=encode_all(encoder,tails,batch,contract,np.zeros(len(rows),int))
        for name in names:g[name][q,:len(rows)]=f[name]['globals'][0].cpu().numpy();z[name][q]=f[name]['logits'][0].cpu().numpy()
        if q%256==0:state('INFERENCE_RECIPROCAL',active_process=True,pid=e.r.a.os.getpid(),done=q,total=len(views))
    cs=npz(D/'cases.npz');packed=np.load(D/'fingerprints.npy');query_ids=np.stack([cs['query_a'],cs['query_b']],1).reshape(-1)
    candidates=np.repeat(np.stack([cs['qa'],cs['qb']],1),2,axis=0);buffers={n:[] for n in names};raw_buffer=[]
    for lo in range(0,len(query_ids),64):
        qi=query_ids[lo:lo+64];bits=torch.tensor(np.unpackbits(packed[candidates[lo:lo+64]],axis=-1).astype(np.float32),device='cuda')
        for name,head in dict(baseline=teacher,**heads).items():
            contexts=[torch.tensor(np.array(g[name][j,:int(nviews[j])],copy=True),device='cuda') for j in qi]
            gm=torch.stack([v.mean(0) for v in contexts]);zz=torch.tensor(np.array(z[name][qi],copy=True),device='cuda')
            raw=torch.einsum('bd,bkd->bk',zz.double(),bits.double());value,_=head(bits,gm,contexts,zz,raw)
            buffers[name].append(value.cpu().numpy())
            if name=='baseline':raw_buffer.append(raw.cpu().numpy())
    score={n:np.concatenate(v).reshape(-1,2,2) for n,v in buffers.items()};ref=npz(E/'pair_scores.npz')
    errors['baseline']=max(errors['baseline'],float(abs(score['baseline']-ref['baseline']).max()))
    errors['raw']=max(errors['raw'],float(abs(np.concatenate(raw_buffer).reshape(-1,2,2)-ref['frozen']).max()))
    score.update(baseline=ref['baseline'],frozen=ref['frozen'],prior=ref['prior'],pair_only=ref['pair_unfrozen'])
    for name in ARMS:score[name+'_swap']=score['baseline']+(score[name]-score['baseline'])[:,::-1,:]
    assert np.array_equal(score['pair_only_swap'],ref['pair_unfrozen_swap'])
    path=R/'pair_scores.npz';np.savez_compressed(path,**score);files.append(path)
    counts['pairs']=dict(cases=len(cs['pair']),query_contexts=len(views))
    assert errors['baseline']<.002 and errors['raw']<1e-8,errors
    for n,m in models.items():assert e.r.a.old.old.digest_model(m)==digests[n],n
    assert torch.cuda.max_memory_reserved()/1024**3<=6;c.disk()
    c.save(R/'SCORE_FREEZE.json',dict(utc=c.utc(),seconds=time.monotonic()-started,files={p.name:c.sha(p) for p in files},
        counts=counts,baseline_replay=errors,models_unchanged=True,backend='math_all_arms',reused_pair_only=True,
        peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3,no_reserve=True,alpha=.10,endpoint_fixed=True,
        source_E_score_freeze_sha256=c.sha(E/'SCORE_FREEZE.json')))
