import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from learning import *
def main():
    assert not (HERE/'TRAINING_COMPLETE.json').exists();settings();start=time.monotonic()
    cfg=read(HERE/'config.json');prep=read(HERE/'prepared.json');nets,opts,sched=build();data=Inputs();contract=Targets()
    init=internal(nets,data,contract,0);assert len({json.dumps(v,sort_keys=True) for v in init.values()})==1
    best={a:dict(epoch=0,**init[a]) for a in ARMS};history=[dict(epoch=0,arms=init)];step=0
    for a,n in nets.items():checkpoint(HERE/f'models/{a}_best.pt',dict(model=n.state_dict(),selection=best[a],digest=original.digest_model(n)))
    def last(epoch,batch):
        checkpoint(HERE/'models/last.pt',dict(models={a:n.state_dict() for a,n in nets.items()},optimizers={a:o.state_dict() for a,o in opts.items()},
          schedulers={a:s.state_dict() for a,s in sched.items()},rng=original.rng_state(),position=dict(epoch=epoch,batch=batch,step=step),
          best=best,history=history,config_sha256=sha(HERE/'config.json'),run_freeze_sha256=sha(HERE/'RUN_FREEZE.json')))
    for e in range(cfg['epochs']):
        x={k:np.load(HERE/f'inputs/train_{e}_{k}.npy') for k in ('pairs','ids','negatives','focus','random','bounds')}
        for bi,(lo,hi) in enumerate(zip(x['bounds'][:-1],x['bounds'][1:])):
            if time.monotonic()-start>cfg['max_training_hours']*3600:last(e,bi);raise RuntimeError('Training cap, checkpoint saved; no automatic retry')
            b=data.batch(x['pairs'][lo:hi].reshape(-1));t=contract.get(x['ids'][lo:hi],x['negatives'][lo:hi],require_fit=True)
            f=torch.tensor(np.unpackbits(x['focus'][lo:hi],axis=1),dtype=torch.float32,device='cuda')
            r=torch.tensor(np.unpackbits(x['random'][lo:hi],axis=1),dtype=torch.float32,device='cuda')
            rec=update(nets,opts,sched,b,t,contract,f,r,step);step+=1
            if step%100==0:
                elapsed=time.monotonic()-start;eta=(prep['total_steps']-step)*elapsed/step/60
                v=dict(step=step,total_steps=prep['total_steps'],epoch=e+1,seconds=elapsed,eta_minutes=eta,losses=rec,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3)
                state('TRAINING',active_process=True,pid=os.getpid(),**v)
                with (HERE/'curve.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(utc=utc(),**v))+'\n')
                log('PROGRESS',**v)
            if step%cfg['checkpoint_steps']==0:last(e,bi+1)
        report=internal(nets,data,contract,e+1);history.append(dict(epoch=e+1,arms=report))
        for a,n in nets.items():
            v=report[a]
            if v['open_mrr']>=init[a]['open_mrr']-.01 and v['conditional_mrr']>best[a]['conditional_mrr']+1e-10:
                best[a]=dict(epoch=e+1,**v);checkpoint(HERE/f'models/{a}_best.pt',dict(model=n.state_dict(),selection=best[a],digest=original.digest_model(n)))
        last(e+1,0);log('EPOCH_COMPLETE',epoch=e+1,metrics=report,selected=best)
    assert step==prep['total_steps']
    result=dict(status='TRAINING_COMPLETE',utc=utc(),seconds=time.monotonic()-start,steps=step,views_per_arm=131072,
      selection=best,internal_history=history,selected_hashes={a:sha(HERE/f'models/{a}_best.pt') for a in ARMS},
      peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,cpu_threads=torch.get_num_threads(),development_read=False,
      run_freeze_sha256=sha(HERE/'RUN_FREEZE.json'))
    save(HERE/'TRAINING_COMPLETE.json',result);state('TRAINING_COMPLETE',active_process=False,pid=None);log('TRAINING_COMPLETE',seconds=result['seconds'],selected=best)
if __name__=='__main__':main()
