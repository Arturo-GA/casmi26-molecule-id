import sys,time,gc,os,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtimef import *

def main():
    assert not(R/'CACHE_FREEZE.json').exists();verify('PREPARED.json')
    began=time.monotonic();cfg,spectra,contract,encoder,teacher,heads,tails=load()
    original=e.r.a.old.old.digest_model(encoder);teacher_digest=e.r.a.old.old.digest_model(teacher)
    rows=np.load(R/'cache_rows.npy');old_rows=np.load(E/'cache_rows.npy');where={int(v):i for i,v in enumerate(old_rows)}
    old=e.Cache();prefix=[];offsets=[0];rep=[];logits=[];peaks=0;reused=0
    state('CACHE_REPLAY_FIT',active_process=True,pid=os.getpid(),total=len(rows))
    for i,row in enumerate(rows):
        if int(row) in where:
            j=where[int(row)];x=np.array(old.x[old.offsets[j]:old.offsets[j+1]],copy=True)
            g=np.array(old.rep[j],copy=True);z=np.array(old.z[j],copy=True);reused+=1
        else:
            batch=e.r.a.old.batch(spectra,np.array([[row]]));p,gpu_g,gpu_z=e.prefix_forward(encoder,batch,contract)
            assert int(batch['peak_mask'].sum())==int(spectra.lengths[row])
            x=p[0].cpu().numpy();g=gpu_g[0].cpu().numpy();z=gpu_z[0].cpu().numpy()
        prefix.append(x);rep.append(g);logits.append(z);offsets.append(offsets[-1]+len(x));peaks+=int(spectra.lengths[row])
        if i%512==0:state('CACHE_REPLAY_FIT',active_process=True,pid=os.getpid(),done=i,total=len(rows),seconds=time.monotonic()-began)
    for name,value in [('cache_prefix',np.concatenate(prefix)),('cache_offsets',np.array(offsets)),('cache_representation',np.stack(rep)),('cache_logits',np.stack(logits))]:np.save(R/(name+'.npy'),value)
    del prefix,rep,logits;gc.collect();cache=ReplayCache()
    rc=np.load(R/'replay_cache.npy');cand=np.load(R/'replay_candidates.npy');buffer=[]
    with torch.no_grad():
        for lo in range(0,len(rc),16):
            hi=min(lo+16,len(rc));x,m,g,z=cache.get(rc[lo:hi].reshape(-1))
            bits=torch.tensor(np.unpackbits(contract.fp[np.maximum(cand[lo:hi],0)],axis=-1).astype(np.float32),device='cuda')
            buffer.append(multiview_scores(teacher,bits,g,z).cpu().numpy())
    np.save(R/'teacher_scores.npy',np.concatenate(buffer));del buffer
    inputs_pair=e.inputs();inputs_general=inputs();pair_cache=e.Cache();opts=optimizers(heads,tails,cfg)
    bounds=inputs_pair['train_bounds'];sequence=inputs_pair['train_sequence'];pi=sequence[bounds[0]:bounds[1]]
    ri=inputs_general['replay_sequence'][:4]
    # Initial cached replay, baseline parity and KL check before any update.
    with torch.no_grad():
        x,m,g,z=cache.get(inputs_general['replay_cache'][ri].reshape(-1));rr,rz=tails['replay'](x,m,contract)
        cache_error=max(float(abs(rr-g).max()),float(abs(rz-z).max()));assert cache_error<2e-4,cache_error
        cc=inputs_general['replay_candidates'][ri];bits=torch.tensor(np.unpackbits(contract.fp[np.maximum(cc,0)],axis=-1).astype(np.float32),device='cuda')
        a=multiview_scores(heads['replay'],bits,rr,rz);b=torch.tensor(inputs_general['teacher_scores'][ri],device='cuda')
        score_error=float(abs(a-b).max());assert score_error<.002,score_error
        valid=torch.tensor(cc>=0,device='cuda');la=(a/10).masked_fill(~valid,-1e9).log_softmax(-1);pb=(b/10).masked_fill(~valid,-1e9).softmax(-1)
        init_kl=float(F.kl_div(la,pb,reduction='batchmean'));assert abs(init_kl)<1e-7,init_kl
    # A tiny discarded replay proves the reused pair-only control has the exact
    # same update contract; do not repeat its full 1152-step scientific job.
    pheads={n:copy.deepcopy(teacher).requires_grad_(True) for n in e.ARMS};ptail=copy.deepcopy(tails['replay'])
    popts=e.optimizers(pheads,ptail,cfg);previous=[c.c.json.loads(v) for v in (E/'training.jsonl').read_text().splitlines()[:3]]
    control_error=0.
    for si in range(3):
        pidx=sequence[bounds[si]:bounds[si+1]]
        got=e.step(pheads,ptail,popts,pair_cache,inputs_pair,contract,pidx,cfg,audit=True)['pair_unfrozen']
        ref=previous[si]['arms']['pair_unfrozen']
        control_error=max(control_error,max(abs(got[k]-ref[k]) for k in got if got[k] is not None))
    assert control_error<1e-7,control_error
    del pheads,ptail,popts;gc.collect();torch.cuda.empty_cache()
    losses=[step(heads,tails,opts,pair_cache,cache,inputs_pair,inputs_general,contract,pi,ri,cfg,audit=True) for _ in range(16)]
    for name in NEW_ARMS:assert losses[-1][name]['loss']<losses[0][name]['loss']
    psizes=np.diff(pair_cache.offsets)[inputs_pair['pair_cache']];gsizes=np.diff(cache.offsets)[inputs_general['replay_cache']]
    worst=max(range(cfg['steps']),key=lambda si:max(int(psizes[sequence[bounds[si]:bounds[si+1]]].max()),int(gsizes[inputs_general['replay_sequence'][si*4:(si+1)*4]].max())))
    start=time.monotonic();step(heads,tails,opts,pair_cache,cache,inputs_pair,inputs_general,contract,sequence[bounds[worst]:bounds[worst+1]],inputs_general['replay_sequence'][worst*4:(worst+1)*4],cfg,audit=True)
    torch.cuda.synchronize();step_seconds=time.monotonic()-start
    assert e.r.a.old.old.digest_model(teacher)==teacher_digest and e.r.a.old.old.digest_model(encoder)==original
    assert all(p.grad is None for p in teacher.parameters()) and all(p.grad is None for p in encoder.parameters())
    assert torch.cuda.max_memory_reserved()/1024**3<=6;c.disk()
    files=[R/(n+'.npy') for n in ('cache_prefix','cache_offsets','cache_representation','cache_logits','teacher_scores')]
    c.save(R/'CACHE_FREEZE.json',dict(utc=c.utc(),files={p.name:c.sha(p) for p in files},fit_rows=len(rows),reused_rows=reused,all_peaks=peaks,
        source_pins={str(p.relative_to(c.ROOT)):c.sha(p) for p in [Path(__file__),R/'runtimef.py',R/'commonf.py']},teacher_unchanged=True))
    out=dict(status='PASS_DISCARDED_FIT_UPDATES',utc=c.utc(),seconds=time.monotonic()-began,cache_replay_error=cache_error,
        initial_score_error=score_error,initial_kl=init_kl,pair_only_three_step_replay_error=control_error,
        allowed_encoder_gradients=True,forbidden_gradients=False,teacher_and_original_unchanged=True,
        technical_updates_discarded=True,losses=losses,worst_step=worst,two_arm_update_seconds=step_seconds,
        peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3,prepared_sha256=c.sha(R/'PREPARED.json'),cache_freeze_sha256=c.sha(R/'CACHE_FREEZE.json'))
    c.save(R/'PREFLIGHT.json',out);state('PREFLIGHT_PASS',active_process=False);cycle('PREFLIGHT_PASS')
    print(c.c.json.dumps({k:v for k,v in out.items() if k!='losses'}),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:state('FAILED_TECHNICAL_INSPECT',active_process=False,error=repr(exc),traceback=traceback.format_exc());raise
