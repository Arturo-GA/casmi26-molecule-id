import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from learning import *

def main():
    assert not (HERE/'TRAINING_COMPLETE.json').exists();torch_settings(torch);start=time.monotonic()
    nets,opts,schedulers=build();data=Inputs();contract=Targets();cfg=read(HERE/'config.json');prepared=read(HERE/'prepared.json')
    initial={a:digest(n) for a,n in nets.items()};assert initial==read(HERE/'checks/smoke.json')['initial_model_digests']
    init=internal_evaluate(nets,data,contract,0);best={a:dict(epoch=0,**init['arms'][a]) for a in ARMS};history=[init]
    assert init['arms'][ARMS[0]]==init['arms'][ARMS[1]]
    for a,n in nets.items():write_checkpoint(HERE/f'models/{a}_best.pt',dict(model=n.state_dict(),epoch=0,criterion=best[a],model_digest=initial[a]))
    step=0;metrics_log=HERE/'training_curve.jsonl'
    for epoch in range(2):
        p=np.load(HERE/f'inputs/train_{epoch}_pairs.npy');ids=np.load(HERE/f'inputs/train_{epoch}_ids.npy')
        neg=np.load(HERE/f'inputs/train_{epoch}_negatives.npy');codes=np.load(HERE/f'inputs/train_{epoch}_modes.npy');bounds=np.load(HERE/f'inputs/train_{epoch}_bounds.npy')
        sums={a:0. for a in ARMS};n_seen=0
        for batch,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
            if time.monotonic()-start>cfg['max_training_hours']*3600:
                write_checkpoint(HERE/'models/last.pt',checkpoint(nets,opts,schedulers,dict(epoch=epoch,batch=batch,step=step)))
                raise RuntimeError('Predeclared training time cap reached; checkpoint saved, no automatic retry')
            b=data.batch(p[lo:hi].reshape(-1));target=contract.get(ids[lo:hi],neg[lo:hi],require_fit=True)
            records=update(nets,opts,schedulers,b,target,contract,codes[lo:hi],step);step+=1;n_seen+=int(hi-lo)
            for a in ARMS:sums[a]+=records[a]['loss']*int(hi-lo)
            if step%100==0:
                elapsed=time.monotonic()-start;remaining=max(0.,(prepared['total_steps']-step)*elapsed/step)
                progress=dict(utc=utc(),step=step,total_steps=prepared['total_steps'],epoch=epoch+1,identities_this_epoch=n_seen,
                    seconds=elapsed,eta_minutes=remaining/60,losses={a:sums[a]/n_seen for a in ARMS},peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3)
                with metrics_log.open('a',encoding='utf8') as f:f.write(json.dumps(progress)+'\n')
                state('TRAINING',active_process=True,pid=os.getpid(),**{k:v for k,v in progress.items() if k!='utc'});log('TRAINING_PROGRESS',**progress)
            if step%cfg['checkpoint_every_steps']==0:write_checkpoint(HERE/'models/last.pt',checkpoint(nets,opts,schedulers,dict(epoch=epoch,batch=batch+1,step=step)))
        result=internal_evaluate(nets,data,contract,epoch+1);history.append(result)
        for a in ARMS:
            value=result['arms'][a];eligible=value['clean_mrr']>=init['arms'][a]['clean_mrr']-.01
            if eligible and value['objective']>best[a]['objective']+1e-10:
                best[a]=dict(epoch=epoch+1,**value)
                write_checkpoint(HERE/f'models/{a}_best.pt',dict(model=nets[a].state_dict(),epoch=epoch+1,criterion=best[a],model_digest=digest(nets[a])))
        write_checkpoint(HERE/'models/last.pt',checkpoint(nets,opts,schedulers,dict(epoch=epoch+1,batch=0,step=step)))
        log('EPOCH_COMPLETE',epoch=epoch+1,internal=result['arms'],selected=best)
    assert step==prepared['total_steps']
    complete=dict(status='TRAINING_COMPLETE_PREDICTIONS_PENDING',utc=utc(),seconds=time.monotonic()-start,steps=step,
        identity_epochs=2,view_presentations_per_arm=131072,initial_model_digests=initial,selection=best,
        selected_checkpoint_hashes={a:sha(HERE/f'models/{a}_best.pt') for a in ARMS},
        peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,cpu_threads=torch.get_num_threads(),
        internal_history=[dict(epoch=r['epoch'],arms=r['arms']) for r in history],
        config_sha256=sha(HERE/'config.json'),run_freeze_sha256=sha(HERE/'RUN_FREEZE.json'),development_read_during_training=False)
    save(HERE/'TRAINING_COMPLETE.json',complete);state('TRAINING_COMPLETE_PREDICTIONS_PENDING',active_process=False,pid=None)
    log('TRAINING_COMPLETE',seconds=complete['seconds'],selection=best)

if __name__=='__main__':main()
