import sys,os,time,gc,msvcrt,subprocess,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtimef import *

def main():
    lock=(R/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    assert not(R/'STARTED.json').exists(),'Do not duplicate a completed or active job'
    verify();assert c.read(R/'PREFLIGHT.json')['status']=='PASS_DISCARDED_FIT_UPDATES';assert c.read(R/'INFERENCE_SMOKE.json')['status']=='PASS'
    began=time.monotonic();cfg,data,contract,encoder,teacher,heads,tails=load()
    initial=e.r.a.old.old.digest_model(teacher);assert all(e.r.a.old.old.digest_model(h)==initial for h in heads.values())
    source=e.r.a.old.old.digest_model(encoder);original_layer=e.r.a.old.old.digest_model(tails['replay'].layer)
    frozen={n:(e.r.a.old.old.digest_model(t.norm),e.r.a.old.old.digest_model(t.fingerprint)) for n,t in tails.items()}
    pair_data=e.inputs();general=inputs();pc=e.Cache();rc=ReplayCache();opts=optimizers(heads,tails,cfg)
    c.save(R/'STARTED.json',dict(utc=c.utc(),pid=os.getpid(),initial_head_digest=initial,run_freeze_sha256=c.sha(R/'RUN_FREEZE.json')))
    state('TRAINING',active_process=True,pid=os.getpid(),step=0,total_steps=cfg['steps']);cycle('TRAINING',True,pid=os.getpid(),launch_utc=c.utc(),local_gpu=True)
    pb=pair_data['train_bounds'];ps=pair_data['train_sequence'];rb=general['replay_bounds'];rs=general['replay_sequence'];pair_seen=general_seen=0
    assert len(pb)==len(rb)==cfg['steps']+1
    with (R/'training.jsonl').open('x',encoding='utf-8') as stream:
        for si in range(cfg['steps']):
            assert time.monotonic()-began<cfg['max_runtime_seconds']
            pi=ps[pb[si]:pb[si+1]];ri=rs[rb[si]:rb[si+1]]
            record=step(heads,tails,opts,pc,rc,pair_data,general,contract,pi,ri,cfg,audit=si==0)
            pair_seen+=2*len(pi);general_seen+=2*len(ri)
            event=dict(step=si+1,utc=c.utc(),pair_spectral_presentations=pair_seen,replay_spectral_presentations=general_seen,
                spectral_presentations=pair_seen+general_seen,elapsed_seconds=time.monotonic()-began,arms=record)
            stream.write(c.c.json.dumps(event)+'\n')
            if (si+1)%50==0:
                stream.flush();c.disk();assert torch.cuda.max_memory_reserved()/1024**3<=6
                state('TRAINING',active_process=True,pid=os.getpid(),step=si+1,total_steps=cfg['steps'],elapsed_seconds=event['elapsed_seconds'])
                print(c.c.json.dumps(event),flush=True)
    assert pair_seen==9216 and general_seen==9216
    assert e.r.a.old.old.digest_model(teacher)==initial and e.r.a.old.old.digest_model(encoder)==source
    assert all(p.grad is None for p in encoder.parameters()) and all(p.grad is None for p in teacher.parameters())
    for n,t in tails.items():
        assert (e.r.a.old.old.digest_model(t.norm),e.r.a.old.old.digest_model(t.fingerprint))==frozen[n]
        assert e.r.a.old.old.digest_model(t.layer)!=original_layer
    (R/'models').mkdir(exist_ok=True);files={}
    for n in NEW_ARMS:
        for suffix,model in [('',heads[n]),('_tail',tails[n])]:
            p=R/f'models/{n}{suffix}.pt';torch.save(dict(model=model.state_dict(),arm=n,step=cfg['steps'],run_freeze_sha256=c.sha(R/'RUN_FREEZE.json')),p)
            files[str(p.relative_to(R))]=c.sha(p)
    c.save(R/'TRAINING_COMPLETE.json',dict(utc=c.utc(),seconds=time.monotonic()-began,steps=cfg['steps'],files=files,
        pair_spectral_presentations=pair_seen,replay_spectral_presentations=general_seen,teacher_unchanged=True,original_encoder_unchanged=True,
        frozen_projection_and_norm_unchanged=True,last_layers_changed=True,peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3,
        pair_only_control_reused=True))
    del opts,pc,rc,pair_data,general;gc.collect();torch.cuda.empty_cache()
    from inferf import infer
    infer(data,contract,encoder,teacher,heads,tails)
    del data,contract,encoder,teacher,heads,tails,t,model;gc.collect();torch.cuda.empty_cache()
    state('CPU_EVALUATION',active_process=True,pid=os.getpid())
    subprocess.run([str(c.CPU),'-X','utf8','-I','-B',str(R/'evaluatef.py')],cwd=c.ROOT,check=True,timeout=1200)
    state('COMPLETE_PENDING_REVIEW',active_process=False,pid=os.getpid())

if __name__=='__main__':
    try:main()
    except Exception as exc:
        state('FAILED_INSPECT_NO_AUTORETRY',active_process=False,error=repr(exc),traceback=traceback.format_exc())
        cycle('FAILED_INSPECT_NO_AUTORETRY',False,error=repr(exc));raise
