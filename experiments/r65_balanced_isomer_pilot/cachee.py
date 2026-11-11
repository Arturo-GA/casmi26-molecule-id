import sys,os,time,gc,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtimee import *
os.environ['CUDA_CACHE_PATH']=str(E/'cache/cuda')

def main():
    assert not(E/'CACHE_FREEZE.json').exists() and not(E/'PREFLIGHT.json').exists()
    for n,h in c.read(E/'PREPARED.json')['files'].items():assert c.sha(c.ROOT/n)==h,n
    began=time.monotonic();cfg,spectra,contract,encoder,heads,tail=load();rows=np.load(E/'cache_rows.npy')
    frozen_digest=r.a.old.old.digest_model(encoder);layer_digest=r.a.old.old.digest_model(tail.layer)
    prefix=[];offsets=[0];rep=[];logits=[];peaks=0
    state('CACHING_FIT_PREFIX',active_process=True,pid=os.getpid(),total=len(rows))
    for i,row in enumerate(rows):
        b=r.a.old.batch(spectra,np.array([[row]]));p,g,z=prefix_forward(encoder,b,contract)
        assert len(p)==1 and int(b['peak_mask'].sum())==int(spectra.lengths[row])
        prefix.append(p[0].cpu().numpy());rep.append(g[0].cpu().numpy());logits.append(z[0].cpu().numpy())
        offsets.append(offsets[-1]+len(p[0]));peaks+=int(b['peak_mask'].sum())
        if i%256==0:state('CACHING_FIT_PREFIX',active_process=True,pid=os.getpid(),done=i,total=len(rows),seconds=time.monotonic()-began)
    for name,value in [('cache_prefix',np.concatenate(prefix)),('cache_offsets',np.array(offsets)),('cache_representation',np.stack(rep)),('cache_logits',np.stack(logits))]:np.save(E/(name+'.npy'),value)
    del prefix,rep,logits,p,g,z,b;gc.collect();torch.cuda.empty_cache()
    cache=Cache();data=inputs();opts=optimizers(heads,tail,cfg)
    sizes=np.diff(cache.offsets)[data['pair_cache']]
    bounds=data['train_bounds'];seq=data['train_sequence']
    worst=max(range(len(bounds)-1),key=lambda i:int(sizes[seq[bounds[i]:bounds[i+1]]].max()))
    ids=seq[bounds[0]:bounds[1]];indices=data['pair_cache'][ids].reshape(-1)
    x,mask,rep,z=cache.get(indices)
    with torch.no_grad():
        ur,uz=tail(x,mask,contract);replay=max(float((rep-ur).abs().max()),float((z-uz).abs().max()))
        assert replay<2e-4,replay
        cp=np.repeat(data['pair_identity'][ids,None,:],2,axis=1).reshape(-1,2)
        fp=torch.tensor(np.unpackbits(contract.fp[cp],axis=-1).astype(np.float32),device='cuda')
        fscore=head_score(heads['pair_frozen'],fp,rep,z);uscore=head_score(heads['pair_unfrozen'],fp,ur,uz)
        score_error=float((fscore-uscore).abs().max());assert score_error<.002,score_error
    del ur,uz,fscore,uscore,x,mask,rep,z,fp
    losses=[]
    for _ in range(16):losses.append(step(heads,tail,opts,cache,data,contract,ids,cfg,audit=True))
    for name in ARMS:assert losses[-1][name]['ranking_loss']<losses[0][name]['ranking_loss'],(name,losses[0],losses[-1])
    assert r.a.old.old.digest_model(tail.layer)!=layer_digest
    assert r.a.old.old.digest_model(encoder)==frozen_digest and all(p.grad is None for p in encoder.parameters())
    ids=seq[bounds[worst]:bounds[worst+1]];start=time.monotonic()
    step(heads,tail,opts,cache,data,contract,ids,cfg,audit=True);torch.cuda.synchronize();step_seconds=time.monotonic()-start
    assert torch.cuda.max_memory_reserved()/1024**3<=6;c.disk()
    files=[E/(n+'.npy') for n in ('cache_prefix','cache_offsets','cache_representation','cache_logits')]
    c.save(E/'CACHE_FREEZE.json',dict(utc=c.utc(),files={p.name:c.sha(p) for p in files},fit_rows=len(rows),all_peaks=peaks,
        source_pins={str(p.relative_to(c.ROOT)):c.sha(p) for p in list(E.glob('*.py'))},teacher_encoder_unchanged=True))
    result=dict(status='PASS_DISCARDED_FIT_UPDATES',utc=c.utc(),seconds=time.monotonic()-began,cache_replay_error=replay,
        initial_pair_score_error=score_error,head_initializations_equal=True,allowed_encoder_gradients=True,forbidden_encoder_gradients=False,
        prefix_encoder_unchanged=True,technical_updates_discarded=True,learning_losses=losses,
        worst_scheduled_step=worst,three_arm_update_seconds=step_seconds,peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3,
        parameters=dict(head=sum(p.numel() for p in heads['pair_frozen'].parameters()),trainable_last_layer=sum(p.numel() for p in tail.layer.parameters())),
        prepared_sha256=c.sha(E/'PREPARED.json'),cache_freeze_sha256=c.sha(E/'CACHE_FREEZE.json'))
    c.save(E/'PREFLIGHT.json',result);state('PREFLIGHT_PASS',active_process=False);cycle('PREFLIGHT_PASS')
    print(c.c.json.dumps({k:v for k,v in result.items() if k!='learning_losses'}),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        state('FAILED_TECHNICAL_INSPECT',active_process=False,error=repr(exc),traceback=traceback.format_exc());raise
