"""Single, resumable R33 run. Scientific training starts only after successful smoke."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r33_common import *
import argparse,traceback,msvcrt,gc,numpy as np,torch
from runtime import *
from evaluation import evaluate,TERMS

class AlreadyRunning(RuntimeError):pass

def acquire_lock():
    path=HERE/'training.lock';f=path.open('a+b');f.seek(0)
    if not f.read(1):f.write(b'0');f.flush()
    f.seek(0)
    try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
    except OSError as exc:
        f.close();raise AlreadyRunning('Another R33 trainer owns the lock; existing state is preserved') from exc
    return f

def main(resume):
    lock=acquire_lock();started=time.monotonic();cfg=read(HERE/'config.json');prep=read(HERE/'prepared.json')
    freeze=read(HERE/'RUN_FREEZE.json');assert freeze['status']=='READY_TO_START'
    for path,digest in freeze['files'].items():assert sha(HERE/path)==digest,path
    for path,digest in freeze['R32_code'].items():assert sha(R32/path)==digest,path
    assert read(HERE/'checks/smoke.json')['status']=='PASS_R33_SMOKE';disk()
    torch_settings(torch);data=TrainingData(R32/'data')
    train_pairs=np.load(HERE/'inputs/train_pairs.npy',mmap_mode='r');dev=np.load(HERE/'inputs/development_pairs.npy')
    db=np.load(HERE/'inputs/development_boundaries.npy');groups=read(HERE/'inputs/groups.json');prior=np.load(HERE/'inputs/mass_prior.npy')
    model,control,opts,scheds=build(cfg,prep['total_steps'],cfg['seed'])
    models=HERE/'models';models.mkdir(exist_ok=True);last=models/'last.pt';history=[]
    if resume:
        assert last.exists();position=restore(last,model,control,opts,scheds)
        assert position['freeze_sha256']==sha(HERE/'RUN_FREEZE.json')
        history=position['history'];attempt=position['attempt']+1;position['attempt']=attempt
        if position['epoch']>=8:raise RuntimeError('Training already complete; no automatic restart')
    else:
        assert not last.exists() and not (models/'initial.pt').exists(),'Use explicit --resume after reconciliation'
        attempt=1;position=dict(epoch=0,batch_index=0,step=0,elapsed_seconds=0.,best_score=None,
            history=[],attempt=attempt,presentations=0,freeze_sha256=sha(HERE/'RUN_FREEZE.json'),initial_normalizers=None)
        write_checkpoint(models/'initial.pt',checkpoint_payload(model,control,opts,scheds,position))
    prior_elapsed=position['elapsed_seconds'];logs=HERE/'logs';logs.mkdir(exist_ok=True)
    logpath=logs/f'train_attempt{attempt}.jsonl';assert not logpath.exists()
    state('INITIAL_VALIDATION' if position['initial_normalizers'] is None else 'TRAINING',active_process=True,pid=os.getpid(),
        started_utc=utc(),attempt=attempt,step=position['step'],total_steps=prep['total_steps'],epoch=position['epoch'],
        main_training_started=True,error=None,traceback=None)
    if position['initial_normalizers'] is None:
        initial=evaluate(model,control,data,dev,db,HERE/'evaluation','epoch00_initial',groups,prior)
        position['initial_normalizers']=initial['strata']['all']['values'][:4]
        assert min(position['initial_normalizers'])>0
        position['history']=[dict(epoch=0,score=4.,evaluation='epoch00_initial.json')]
        position['elapsed_seconds']=prior_elapsed+time.monotonic()-started
        write_checkpoint(last,checkpoint_payload(model,control,opts,scheds,position))
    step_times=[];rolling=[]
    try:
        with logpath.open('a',encoding='utf-8') as log:
            for epoch in range(position['epoch'],8):
                bounds=np.load(HERE/f'inputs/train_boundaries_{epoch}.npy')
                start_batch=position['batch_index'] if position['epoch']==epoch else 0
                for bi in range(start_batch,len(bounds)-1):
                    elapsed=prior_elapsed+time.monotonic()-started
                    if elapsed>=cfg['initial_execution_cap_hours']*3600:
                        position.update(epoch=epoch,batch_index=bi,elapsed_seconds=elapsed)
                        write_checkpoint(last,checkpoint_payload(model,control,opts,scheds,position))
                        state('TIME_LIMIT_SAVED',active_process=False,pid=None,step=position['step'],epoch=epoch,elapsed_seconds=elapsed)
                        print('TIME_LIMIT_SAVED',flush=True);return
                    torch.cuda.synchronize();t0=time.perf_counter();rows=train_pairs[epoch,bounds[bi]:bounds[bi+1]].reshape(-1)
                    b,t=data.batch(rows,device='cuda',masked=True,seed=cfg['seed']+epoch*1000000+bi,require_fit=True)
                    losses=update(model,control,opts,scheds,b,t);torch.cuda.synchronize();duration=time.perf_counter()-t0
                    step_times.append(duration);rolling.append(losses)
                    position.update(epoch=epoch,batch_index=bi+1,step=position['step']+1,
                        presentations=position['presentations']+len(rows),elapsed_seconds=prior_elapsed+time.monotonic()-started)
                    del b,t
                    if position['step']%100==0 or bi==len(bounds)-2:
                        means=[{key:float(np.mean([r[arm][key] for r in rolling])) for key in rolling[0][arm]} for arm in [0,1]]
                        rate=float(np.mean(step_times[-100:]));eta=rate*(prep['total_steps']-position['step'])/3600
                        event=dict(utc=utc(),step=position['step'],epoch=epoch+1,batch_index=bi+1,loss=means,
                            lr=opts[0].param_groups[0]['lr'],seconds_per_step=rate,remaining_step_hours=eta,
                            presentations=position['presentations'],allocated_gib=torch.cuda.memory_allocated()/1024**3,
                            peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,elapsed_seconds=position['elapsed_seconds'])
                        log.write(json.dumps(event)+'\n');log.flush();rolling=[]
                        state('TRAINING',active_process=True,pid=os.getpid(),**event,total_steps=prep['total_steps'])
                        print('PROGRESS',json.dumps(event),flush=True)
                    if position['step']%cfg['checkpoint_every_steps']==0:
                        write_checkpoint(last,checkpoint_payload(model,control,opts,scheds,position))
                # Checkpoint the exact state before validation. Completed evaluations can
                # be replayed from their hashes if a process stops between output/save.
                write_checkpoint(last,checkpoint_payload(model,control,opts,scheds,position))
                state('VALIDATING',active_process=True,pid=os.getpid(),epoch=epoch+1,step=position['step'])
                result=evaluate(model,control,data,dev,db,HERE/'evaluation',f'epoch{epoch+1:02d}',groups,prior)
                main_values=result['strata']['all']['values'][:4]
                score=float(np.sum(np.array(main_values)/position['initial_normalizers']))
                position['history'].append(dict(epoch=epoch+1,score=score,evaluation=f'epoch{epoch+1:02d}.json'))
                improved=position['best_score'] is None or score<position['best_score']
                if improved:position['best_score']=score
                position.update(epoch=epoch+1,batch_index=0,elapsed_seconds=prior_elapsed+time.monotonic()-started)
                payload=checkpoint_payload(model,control,opts,scheds,position)
                write_checkpoint(last,payload)
                if improved:write_checkpoint(models/'best_development.pt',payload)
                save(HERE/'learning_curve.json',dict(history=position['history'],normalizers=position['initial_normalizers'],
                    selection_is_development_only=True,structure_accuracy_not_measured=True))
                print('EPOCH_COMPLETE',epoch+1,'selection_score',score,flush=True);gc.collect()
        assert position['step']==prep['total_steps'] and position['presentations']==1811648
        save(HERE/'TRAINING_COMPLETE.json',dict(status='PRETRAINING_COMPLETE_PENDING_STRUCTURAL_PROBE',utc=utc(),
            epochs=8,steps=position['step'],presentations=position['presentations'],expected_unique_records=606596,
            elapsed_seconds=position['elapsed_seconds'],best_development_score=position['best_score'],
            last_checkpoint_sha256=sha(last),best_checkpoint_sha256=sha(models/'best_development.pt'),
            history=position['history'],no_confirmation_access=True,no_submission=True,
            warning='Pretext losses do not establish molecular identification improvement'))
        state('PRETRAINING_COMPLETE_PENDING_STRUCTURAL_PROBE',active_process=False,pid=None,epoch=8,
            step=position['step'],elapsed_seconds=position['elapsed_seconds'],main_training_started=True)
        print('TRAINING_COMPLETE',flush=True)
    except BaseException as exc:
        state('TRAINING_ERROR',active_process=False,pid=None,error=repr(exc),traceback=traceback.format_exc(),
            latest_completed_step=position['step'],last_checkpoint=str(last))
        raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    try:main(args.resume)
    except AlreadyRunning:
        raise
    except BaseException as exc:
        state('TRAINING_ERROR',active_process=False,pid=None,error=repr(exc),traceback=traceback.format_exc());raise
