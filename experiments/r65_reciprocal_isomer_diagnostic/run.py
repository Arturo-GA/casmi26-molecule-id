import sys,os,time,gc,msvcrt,subprocess,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commond import *
import runtimec as r
import numpy as np,torch
os.environ['CUDA_CACHE_PATH']=str(D/'cache/cuda')

def verify():
    for n,h in c.read(D/'PREPARED.json')['files'].items():assert c.sha(c.ROOT/n)==h,n

def loadnpz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

@torch.no_grad()
def batch_scores(query_ids,candidate_ids,g,z,counts,fps,heads,permutation=False):
    gs=torch.as_tensor(g[query_ids],device='cuda')
    zs=torch.as_tensor(z[query_ids],device='cuda')
    contexts=[gs[i,:int(counts[q])] for i,q in enumerate(query_ids)]
    gm=torch.stack([v.mean(0) for v in contexts])
    packed=fps[candidate_ids]
    bits=torch.as_tensor(np.unpackbits(packed,axis=-1).astype(np.float32),device='cuda')
    base=torch.einsum('bd,bkd->bk',zs.double(),bits.double())
    if permutation:bits=bits.flip(1);base=base.flip(1)
    out={'frozen':base.cpu().numpy()}
    for name,head in heads.items():
        scores,residual=head(bits,gm,contexts,zs,base)
        assert torch.isfinite(scores).all() and residual.abs().max()<=2
        out[name]=scores.cpu().numpy()
    return out

@torch.no_grad()
def gpu_main():
    lock=(D/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    assert not(D/'STARTED.json').exists(),'Reconcile receipt, no duplicate launch'
    verify();began=time.monotonic();c.disk()
    c.save(D/'STARTED.json',dict(utc=c.utc(),pid=os.getpid(),prepared_sha256=c.sha(D/'PREPARED.json')))
    state('LOADING_FROZEN_MODELS',active_process=True,pid=os.getpid());cycle('RUNNING',True,pid=os.getpid(),launch_utc=c.utc())
    cfg,data,contract,encoder,heads,_=r.load(include_reused=True)
    for name,head in heads.items():
        path=A/'models/global_step2400.pt' if name=='query_65065' else C/f'models/{name}_step2400.pt'
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        assert checkpoint['step']==2400 and checkpoint['encoder_sha256']==cfg['encoder_sha256']
        head.load_state_dict(checkpoint['model']);head.eval().requires_grad_(False)
    encoder.eval().requires_grad_(False)
    digest={k:r.a.old.old.digest_model(h) for k,h in dict(encoder=encoder,**heads).items()}
    views=np.load(D/'query_views.npy');overrides=np.load(D/'query_condition_override.npy');override_mask=np.load(D/'query_override_mask.npy')
    cases=loadnpz(D/'cases.npz');fps=np.load(D/'fingerprints.npy');counts=(views>=0).sum(1)
    g=np.zeros((len(views),2,320),np.float32);z=np.zeros((len(views),4096),np.float32)
    total_peaks=0
    for q,rr in enumerate(views):
        assert time.monotonic()-began<2700
        rows=rr[rr>=0];b=r.a.old.batch(data,rows[None,:])
        if override_mask[q]:
            b['conditions']=torch.as_tensor(np.broadcast_to(overrides[q],(len(rows),6)).copy(),device='cuda')
        assert int(b['peak_mask'].sum())==int(data.lengths[rows].sum())
        total_peaks+=int(b['peak_mask'].sum())
        f=r.encode(encoder,b,contract,np.zeros(len(rows),int))
        g[q,:len(rows)]=f['globals'][0].cpu().numpy();z[q]=f['logits'][0].cpu().numpy()
        del f,b
        if q%128==0:
            state('ENCODING_FROZEN_QUERIES',active_process=True,pid=os.getpid(),queries_done=q,queries_total=len(views),seconds=time.monotonic()-began)
    # Check the unchanged native input path against its archived logits.
    archived=np.load(c.R63/'transfer/predictions/mass_outer.npy',mmap_mode='r');native=np.flatnonzero(cases['setting']==0)
    replay=0.
    for side in ('a','b'):
        replay=max(replay,float(np.max(abs(z[cases[f'query_{side}'][native]]-archived[cases[f'q{side}'][native]]))))
    assert replay<2e-4,replay
    query_ids=np.stack([cases['query_a'],cases['query_b']],1).reshape(-1)
    candidate_ids=np.repeat(np.stack([cases['qa'],cases['qb']],1),2,axis=0)
    # No label-based choices in this technical check; first four fixed cases.
    normal=batch_scores(query_ids[:8],candidate_ids[:8],g,z,counts,fps,heads)
    perm=batch_scores(query_ids[:8],candidate_ids[:8],g,z,counts,fps,heads,True)
    permutation_error=max(float(abs(normal[k][:,::-1]-perm[k]).max()) for k in normal)
    assert permutation_error<2e-4,permutation_error
    shared=np.flatnonzero(cases['setting']==2)
    assert np.array_equal(overrides[cases['query_a'][shared]],overrides[cases['query_b'][shared]])
    c.save(D/'PREFLIGHT.json',dict(utc=c.utc(),encoder_replay_error=replay,candidate_permutation_error=permutation_error,
           shared_metadata_equal=True,fingerprint_contract='CPU census replay exact',training=False))
    np.save(D/'query_globals.npy',g);np.save(D/'query_logits.npy',z)
    buffers={name:[] for name in normal}
    for start in range(0,len(query_ids),64):
        assert time.monotonic()-began<2700
        values=batch_scores(query_ids[start:start+64],candidate_ids[start:start+64],g,z,counts,fps,heads)
        for name,value in values.items():buffers[name].append(value)
        if start%1024==0:
            state('SCORING_RECIPROCAL_PAIRS',active_process=True,pid=os.getpid(),directions_done=start,directions_total=len(query_ids),seconds=time.monotonic()-began)
    scores={name:np.concatenate(values).reshape(-1,2,2) for name,values in buffers.items()}
    prior_error=0.
    for seed in SEEDS:
        residual=scores[f'prior_{seed}']-scores['frozen']
        prior_error=max(prior_error,float(abs(residual[:,0]-residual[:,1]).max()))
        scores[f'swap_{seed}']=scores['frozen']+(scores[f'query_{seed}']-scores['frozen'])[:,::-1,:]
    assert prior_error<1e-6,prior_error
    for k,h in dict(encoder=encoder,**heads).items():assert digest[k]==r.a.old.old.digest_model(h),k
    assert torch.cuda.max_memory_reserved()/1024**3<=6;c.disk()
    np.savez_compressed(D/'scores.npz',**scores)
    files=[D/'query_globals.npy',D/'query_logits.npy',D/'scores.npz',D/'PREFLIGHT.json']
    c.save(D/'SCORE_FREEZE.json',dict(utc=c.utc(),seconds=time.monotonic()-began,files={p.name:c.sha(p) for p in files},
        models_unchanged=True,encoder_unchanged=True,peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3,
        encoder_replay_error=replay,prior_query_invariance_error=prior_error,all_peaks_retained=total_peaks,
        total_queries=len(views),total_cases=len(cases['pair']),known_labels_in_pair_design=True,
        blind_identification=False,no_reserved_evaluation=True,no_training=True))
    del encoder,heads,head,h,data,contract;gc.collect();torch.cuda.empty_cache()
    state('CPU_EVALUATION',active_process=True,pid=os.getpid())
    subprocess.run([str(c.CPU),'-X','utf8','-I','-B',str(D/'evaluated.py')],cwd=c.ROOT,check=True,timeout=900)
    state('COMPLETE_PENDING_REVIEW',active_process=False,pid=os.getpid(),results='RESULTS.json')

if __name__=='__main__':
    try:gpu_main()
    except Exception as exc:
        state('FAILED_INSPECT_NO_AUTORETRY',active_process=False,pid=os.getpid(),error=repr(exc),traceback=traceback.format_exc())
        cycle('FAILED_INSPECT_NO_AUTORETRY',False,error=repr(exc));raise
