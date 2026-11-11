import sys,os,time,gc,msvcrt,traceback,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime65 import *
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')

def verify():
    for n,h in read(HERE/'PREPARED.json')['source_pins'].items():assert sha(ROOT/n)==h,n

def get_inputs():
    return (np.load(R63/'inputs/train_pairs.npy'),np.load(R63/'inputs/train_bounds.npy'),
            np.load(R63/'inputs/mass_candidates.npy'),np.load(R63/'inputs/mass_positive.npy'))

def preflight():
    assert not(HERE/'PREFLIGHT.json').exists();verify();began=time.monotonic();cfg,data,contract,encoder,heads=load();pairs,bounds,cand,pos=get_inputs()
    digest=old.old.digest_model(encoder)
    pp=np.load(R63/'inputs/internal_pairs.npy')[:8];b=old.batch(data,pp);features=encode(encoder,b,contract,np.repeat(np.arange(8),2))
    expected=np.load(R63/'predictions/2400_mass_internal.npy',mmap_mode='r')[:8]
    replay=float(np.max(abs(features['logits'].cpu().numpy()-expected)));assert replay<2e-4,replay
    assert features['peak_count']==int(b['peak_mask'].sum()),'Missing local peak'
    opts={a:torch.optim.AdamW(h.parameters(),**cfg['optimizer']) for a,h in heads.items()};times=[];records=[]
    for bi in cfg['preflight_batches']:
        lo,hi=map(int,bounds[bi:bi+2]);b=old.batch(data,pairs[lo:hi],fit=True)
        f=encode(encoder,b,contract,np.repeat(np.arange(hi-lo),2));t=training_target(contract,data,pairs[lo:hi],cand[lo:hi],pos[lo:hi])
        assert f['peak_count']==int(b['peak_mask'].sum())
        base=torch.einsum('bd,bkd->bk',f['logits'].double(),t['fp'].double())
        if bi==0:
            for a,h in heads.items():
                out,res=h(t['fp'][:4],f['global_mean'][:4],contexts(f,a,0,4),f['logits'][:4],base[:4])
                assert torch.equal(out,base[:4]) and torch.count_nonzero(res)==0
            # Several tiny updates are discarded; verify the residual path actually learns.
            for _ in range(3):records.append(update(heads,opts,f,t,cfg,discarded=True))
            with torch.no_grad():
                h=heads['local'];ctx=contexts(f,'local',0,4);args=(t['fp'][:4],f['global_mean'][:4],ctx,f['logits'][:4],base[:4])
                score,_=h(*args);perm=torch.arange(t['fp'].shape[1]-1,-1,-1,device='cuda')
                permuted,_=h(t['fp'][:4,perm],f['global_mean'][:4],ctx,f['logits'][:4],base[:4,perm])
                perr=float((score[:,perm]-permuted).abs().max());assert perr<2e-4,perr
                reordered,_=h(t['fp'][:4],f['global_mean'][:4],[x.flip(0) for x in ctx],f['logits'][:4],base[:4])
                oerr=float((score-reordered).abs().max());assert oerr<2e-4,oerr
                swapped=[torch.cat([f['globals'][i],f['peaks'][(i+1)%4]],0) for i in range(4)]
                changed,_=h(t['fp'][:4],f['global_mean'][:4],swapped,f['logits'][:4],base[:4])
                path_effect=float((score-changed).abs().max());assert path_effect>1e-8,'Local input ignored'
        start=time.monotonic();records.append(update(heads,opts,f,t,cfg,discarded=True));torch.cuda.synchronize();times.append(time.monotonic()-start)
        del f,t,base,b;gc.collect();torch.cuda.empty_cache()
    assert all(p.grad is None and not p.requires_grad for p in encoder.parameters())
    assert old.old.digest_model(encoder)==digest
    peak=torch.cuda.max_memory_reserved()/1024**3;assert peak<=6,peak
    result=dict(status='PASS_DISCARDED_TECHNICAL_UPDATES',utc=utc(),seconds=time.monotonic()-began,replay_error=replay,
        candidate_permutation_error=perr,context_permutation_error=oerr,local_path_plumbing_effect=path_effect,
        encoder_unchanged=True,all_peaks_retained=True,peak_gpu_gib=peak,three_head_step_seconds=times,technical_updates_discarded=True,
        parameters={a:sum(p.numel() for p in h.parameters()) for a,h in heads.items()},technical_losses=records,
        source_pins={str(p.relative_to(ROOT)):sha(p) for p in list(HERE.glob('*.py'))+[HERE/'PROTOCOL.txt',HERE/'PREPARED.json',HERE/'config.json']})
    save(HERE/'PREFLIGHT.json',result);state('PREFLIGHT_PASSED',active_process=False)
    print({k:v for k,v in result.items() if k not in ('source_pins','technical_losses')},flush=True)

def train():
    lock=(HERE/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    assert not(HERE/'STARTED.json').exists(),'Never duplicate a launched run'
    for n,h in read(HERE/'RUN_FREEZE.json')['files'].items():assert sha(ROOT/n)==h,n
    assert read(HERE/'PREFLIGHT.json')['status']=='PASS_DISCARDED_TECHNICAL_UPDATES';verify()
    began=time.monotonic();cfg,data,contract,encoder,heads=load();digest=old.old.digest_model(encoder)
    pairs,bounds,cand,pos=get_inputs();opts={a:torch.optim.AdamW(h.parameters(),**cfg['optimizer']) for a,h in heads.items()}
    save(HERE/'STARTED.json',dict(utc=utc(),pid=os.getpid(),run_freeze_sha256=sha(HERE/'RUN_FREEZE.json')))
    state('TRAINING_HEADS',active_process=True,pid=os.getpid(),step=0,total_steps=2400);views=0
    with (HERE/'training.jsonl').open('x',encoding='utf-8') as stream:
        for step,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:]),1):
            assert time.monotonic()-began<cfg['max_runtime_seconds'],'Bounded run exceeded limit'
            b=old.batch(data,pairs[lo:hi],fit=True);f=encode(encoder,b,contract,np.repeat(np.arange(hi-lo),2))
            t=training_target(contract,data,pairs[lo:hi],cand[lo:hi],pos[lo:hi]);records=update(heads,opts,f,t,cfg)
            views+=2*int(hi-lo);event=dict(step=step,utc=utc(),elapsed_seconds=time.monotonic()-began,views=views,arms=records)
            stream.write(c.json.dumps(event)+'\n');del f,t,b
            if step%50==0:
                disk();stream.flush();state('TRAINING_HEADS',active_process=True,pid=os.getpid(),step=step,total_steps=2400,elapsed_seconds=event['elapsed_seconds'])
                print(c.json.dumps(event),flush=True)
    assert step==2400 and views==75642;assert old.old.digest_model(encoder)==digest
    assert all(p.grad is None for p in encoder.parameters())
    models=HERE/'models';models.mkdir(exist_ok=True);paths=[]
    for a,h in heads.items():
        path=models/f'{a}_step2400.pt';torch.save(dict(model=h.state_dict(),arm=a,step=2400,encoder_sha256=cfg['encoder_sha256'],run_freeze_sha256=sha(HERE/'RUN_FREEZE.json')),path);paths.append(path)
    save(HERE/'TRAINING_COMPLETE.json',dict(utc=utc(),seconds=time.monotonic()-began,steps=step,views_per_arm=views,encoder_unchanged=True,
        files={str(p.relative_to(HERE)):sha(p) for p in paths},peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3))
    del opts;gc.collect();torch.cuda.empty_cache();state('FROZEN_INFERENCE',active_process=True,pid=os.getpid())
    from infer65 import infer
    infer(cfg,data,contract,encoder,heads)
    del data,contract,encoder,heads,h;gc.collect();torch.cuda.empty_cache()
    state('CPU_EVALUATION',active_process=True,pid=os.getpid())
    subprocess.run([str(CPU),'-X','utf8','-I','-B',str(HERE/'evaluate65.py')],cwd=ROOT,check=True,timeout=900)
    state('COMPLETE_AUDITED_REPRESENTATION_PILOT',active_process=False,pid=os.getpid(),results='RESULTS.json')

if __name__=='__main__':
    try:
        if sys.argv[1]=='preflight':preflight()
        elif sys.argv[1]=='train':train()
        else:raise ValueError('Expected preflight or train')
    except Exception as exc:
        state('FAILED_INSPECT_BEFORE_RETRY',active_process=False,pid=os.getpid(),error=repr(exc),traceback=traceback.format_exc());raise
