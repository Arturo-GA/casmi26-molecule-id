import sys,os,time,gc,msvcrt,subprocess,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtimee import *
os.environ['CUDA_CACHE_PATH']=str(E/'cache/cuda')

def main():
    lock=(E/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    assert not(E/'STARTED.json').exists(),'No duplicate execution'
    for n,h in c.read(E/'RUN_FREEZE.json')['files'].items():assert c.sha(c.ROOT/n)==h,n
    assert c.read(E/'PREFLIGHT.json')['status']=='PASS_DISCARDED_FIT_UPDATES'
    began=time.monotonic();cfg,spectra,contract,encoder,heads,tail=load();cache=Cache();data=inputs();opts=optimizers(heads,tail,cfg)
    initial=r.a.old.old.digest_model(heads['ordinary']);assert all(r.a.old.old.digest_model(h)==initial for h in heads.values())
    original=r.a.old.old.digest_model(encoder);norm=r.a.old.old.digest_model(tail.norm);fp=r.a.old.old.digest_model(tail.fingerprint);last=r.a.old.old.digest_model(tail.layer)
    c.save(E/'STARTED.json',dict(utc=c.utc(),pid=os.getpid(),run_freeze_sha256=c.sha(E/'RUN_FREEZE.json'),initial_head_digest=initial))
    cycle('TRAINING',True,pid=os.getpid(),launch_utc=c.utc());state('TRAINING',active_process=True,pid=os.getpid(),step=0,total_steps=cfg['steps'])
    views=0
    with (E/'training.jsonl').open('x',encoding='utf-8') as stream:
        bounds=data['train_bounds'];seq=data['train_sequence']
        for si,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:]),1):
            assert time.monotonic()-began<cfg['max_runtime_seconds']
            record=step(heads,tail,opts,cache,data,contract,seq[lo:hi],cfg,audit=si==1)
            views+=2*int(hi-lo);event=dict(step=si,utc=c.utc(),spectral_presentations=views,elapsed_seconds=time.monotonic()-began,arms=record)
            stream.write(c.c.json.dumps(event)+'\n')
            if si%50==0:
                c.disk();assert torch.cuda.max_memory_reserved()/1024**3<=6;stream.flush()
                state('TRAINING',active_process=True,pid=os.getpid(),step=si,total_steps=cfg['steps'],elapsed_seconds=event['elapsed_seconds']);print(c.c.json.dumps(event),flush=True)
    assert si==cfg['steps'] and views==c.read(E/'PREPARED.json')['spectral_presentations']
    assert r.a.old.old.digest_model(encoder)==original and all(p.grad is None for p in encoder.parameters())
    assert r.a.old.old.digest_model(tail.norm)==norm and r.a.old.old.digest_model(tail.fingerprint)==fp
    assert r.a.old.old.digest_model(tail.layer)!=last
    (E/'models').mkdir(exist_ok=True);files={}
    for name,h in heads.items():
        p=E/f'models/{name}.pt';torch.save(dict(model=h.state_dict(),arm=name,step=si,run_freeze_sha256=c.sha(E/'RUN_FREEZE.json')),p);files[str(p.relative_to(E))]=c.sha(p)
    p=E/'models/updated_tail.pt';torch.save(dict(model=tail.state_dict(),step=si,run_freeze_sha256=c.sha(E/'RUN_FREEZE.json')),p);files[str(p.relative_to(E))]=c.sha(p)
    c.save(E/'TRAINING_COMPLETE.json',dict(utc=c.utc(),seconds=time.monotonic()-began,steps=si,spectral_presentations=views,files=files,
        initial_head_digest=initial,original_encoder_unchanged=True,final_norm_unchanged=True,fingerprint_projection_unchanged=True,
        last_global_layer_changed=True,peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3))
    del opts,cache;gc.collect();torch.cuda.empty_cache()
    from infere import infer
    infer(spectra,contract,encoder,heads,tail)
    del spectra,contract,encoder,heads,tail,h;gc.collect();torch.cuda.empty_cache();state('CPU_EVALUATION',active_process=True,pid=os.getpid())
    subprocess.run([str(c.CPU),'-X','utf8','-I','-B',str(E/'evaluatee.py')],cwd=c.ROOT,check=True,timeout=1200)
    state('COMPLETE_PENDING_REVIEW',active_process=False,pid=os.getpid(),results='RESULTS.json')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        state('FAILED_INSPECT_NO_AUTORETRY',active_process=False,pid=os.getpid(),error=repr(exc),traceback=traceback.format_exc());cycle('FAILED_INSPECT_NO_AUTORETRY',False,error=repr(exc));raise

