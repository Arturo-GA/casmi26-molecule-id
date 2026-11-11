"""One locked, resumable paired R34 run; no automatic retry or submission."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r34_common import *
from runtime import *
from evaluation import evaluate
import argparse,msvcrt,traceback,gc,subprocess

class AlreadyRunning(RuntimeError):pass
def acquire_lock():
    f=(HERE/'training.lock').open('a+b');f.seek(0)
    if not f.read(1):f.write(b'0');f.flush()
    f.seek(0)
    try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
    except OSError as exc:f.close();raise AlreadyRunning('Another R34 process owns training.lock') from exc
    return f

def update_best(evaluation,nets,position,epoch):
    for arm,value in evaluation['arms'].items():
        criterion=[-value['mrr25'],value['fp_bce'],epoch]
        if arm not in position['best'] or criterion<position['best'][arm]['criterion']:
            position['best'][arm]=dict(criterion=criterion,epoch=epoch,metrics=value)
            write_checkpoint(HERE/f'models/{arm}_best_internal.pt',dict(arm=arm,epoch=epoch,model=nets[arm].state_dict(),
                criterion=criterion,metrics=value,run_freeze_sha256=sha(HERE/'RUN_FREEZE.json')))

def main(resume):
    lock=acquire_lock();started=time.monotonic();cfg=read(HERE/'config.json');prep=read(HERE/'prepared.json');freeze=read(HERE/'RUN_FREEZE.json')
    assert freeze['status']=='READY_TO_START_R34'
    for name,digest in freeze['files'].items():assert sha(HERE/name)==digest,name
    for name,digest in freeze['source_pins'].items():assert sha(ROOT/name)==digest,name
    assert read(HERE/'checks/smoke.json')['status']=='PASS_R34_GPU_PREFLIGHT';assert not (HERE/'TRAINING_COMPLETE.json').exists(),'Completed training must not be restarted'
    disk();torch_settings(torch);data=TrainingData(R32/'data');contract=Targets();nets,opts,scheds=build(cfg,prep['total_steps'])
    models=HERE/'models';models.mkdir(exist_ok=True);last=models/'last.pt';pairs=np.load(HERE/'inputs/train_pairs.npy',mmap_mode='r');negatives=np.load(HERE/'inputs/train_negatives.npy',mmap_mode='r')
    if resume:
        assert last.exists();position=restore(last,nets,opts,scheds);assert position['freeze_sha256']==sha(HERE/'RUN_FREEZE.json')
        position['attempt']+=1;assert position['epoch']<8
    else:
        assert not last.exists() and not (models/'initial.pt').exists(),'Reconcile existing run before explicit --resume'
        position=dict(epoch=0,batch_index=0,step=0,presentations=0,elapsed_seconds=0.,attempt=1,best={},history=[],initial_evaluated=False,freeze_sha256=sha(HERE/'RUN_FREEZE.json'))
        write_checkpoint(models/'initial.pt',payload(nets,opts,scheds,position))
    prior_elapsed=position['elapsed_seconds'];logdir=HERE/'logs';logdir.mkdir(exist_ok=True);logpath=logdir/f'train_attempt{position["attempt"]}.jsonl';assert not logpath.exists()
    state('INITIAL_INTERNAL_EVALUATION' if not position['initial_evaluated'] else 'TRAINING',active_process=True,pid=os.getpid(),
        started_utc=utc(),attempt=position['attempt'],step=position['step'],total_steps=prep['total_steps'],main_training_started=True,error=None,traceback=None)
    if not position['initial_evaluated']:
        initial=evaluate(nets,data,contract,'internal','epoch00');update_best(initial,nets,position,0)
        position['history'].append(dict(epoch=0,evaluation='internal/epoch00.json',arms=initial['arms']));position['initial_evaluated']=True
        position['elapsed_seconds']=prior_elapsed+time.monotonic()-started;write_checkpoint(last,payload(nets,opts,scheds,position))
    times=[];rolling=[]
    try:
        with logpath.open('a',encoding='utf-8') as log:
            for epoch in range(position['epoch'],8):
                bounds=np.load(HERE/f'inputs/train_boundaries_{epoch}.npy');first=position['batch_index'] if position['epoch']==epoch else 0
                for bi in range(first,len(bounds)-1):
                    elapsed=prior_elapsed+time.monotonic()-started
                    if elapsed>=cfg['initial_execution_cap_hours']*3600:
                        position.update(epoch=epoch,batch_index=bi,elapsed_seconds=elapsed);write_checkpoint(last,payload(nets,opts,scheds,position))
                        state('TIME_LIMIT_SAVED',active_process=False,pid=None,step=position['step'],epoch=epoch,elapsed_seconds=elapsed);return
                    torch.cuda.synchronize();t0=time.perf_counter();lo,hi=bounds[bi:bi+2];selected=pairs[epoch,lo:hi]
                    b,_=data.batch(selected.reshape(-1),device='cuda',require_fit=True)
                    target=contract.get(np.asarray(data.arrays['molecule'][selected[:,0]]),negatives[epoch,lo:hi],require_fit=True)
                    values=update(nets,opts,scheds,b,target,contract,cfg,position['step']);torch.cuda.synchronize()
                    times.append(time.perf_counter()-t0);rolling.append(values);del b,target
                    position.update(epoch=epoch,batch_index=bi+1,step=position['step']+1,presentations=position['presentations']+2*(hi-lo),elapsed_seconds=prior_elapsed+time.monotonic()-started)
                    if position['step']%100==0 or bi==len(bounds)-2:
                        rate=float(np.mean(times[-100:]));means={a:{k:float(np.mean([v[a][k] for v in rolling])) for k in rolling[0][a]} for a in nets}
                        event=dict(utc=utc(),step=position['step'],epoch=epoch+1,batch_index=bi+1,loss=means,
                            lr=opts['pretrained'].param_groups[0]['lr'],seconds_per_step=rate,remaining_step_hours=rate*(prep['total_steps']-position['step'])/3600,
                            presentations=int(position['presentations']),elapsed_seconds=position['elapsed_seconds'],
                            allocated_gib=torch.cuda.memory_allocated()/1024**3,peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
                        log.write(json.dumps(event)+'\n');log.flush();rolling=[];state('TRAINING',active_process=True,pid=os.getpid(),**event,total_steps=prep['total_steps'])
                        print('PROGRESS',json.dumps(event),flush=True)
                    if position['step']%cfg['checkpoint_every_steps']==0:write_checkpoint(last,payload(nets,opts,scheds,position))
                write_checkpoint(last,payload(nets,opts,scheds,position));state('EVALUATING_INTERNAL',active_process=True,pid=os.getpid(),epoch=epoch+1,step=position['step'])
                result=evaluate(nets,data,contract,'internal',f'epoch{epoch+1:02d}');update_best(result,nets,position,epoch+1)
                position['history'].append(dict(epoch=epoch+1,evaluation=f'internal/epoch{epoch+1:02d}.json',arms=result['arms']))
                position.update(epoch=epoch+1,batch_index=0,elapsed_seconds=prior_elapsed+time.monotonic()-started);write_checkpoint(last,payload(nets,opts,scheds,position))
                save(HERE/'learning_curve.json',dict(history=position['history'],best=position['best'],development_used_for_selection=False))
                print('EPOCH_COMPLETE',epoch+1,json.dumps(position['best']),flush=True);gc.collect()
        assert position['step']==prep['total_steps'] and position['presentations']==prep['view_presentations']
        result=dict(status='TRAINING_COMPLETE_PENDING_DEVELOPMENT',utc=utc(),epochs=8,steps=position['step'],presentations=int(position['presentations']),
            elapsed_seconds=position['elapsed_seconds'],last_checkpoint_sha256=sha(last),best=position['best'],confirmation_access=False)
        save(HERE/'TRAINING_COMPLETE.json',result)
        # Reload independently selected checkpoints; never select from outer development.
        for arm in nets:
            selected=torch.load(HERE/f'models/{arm}_best_internal.pt',map_location='cpu',weights_only=False)
            assert selected['epoch']==position['best'][arm]['epoch'];nets[arm].load_state_dict(selected['model'])
        state('FINAL_OBSERVED_DEVELOPMENT',active_process=True,pid=os.getpid(),step=position['step'],epoch=8)
        evaluate(nets,data,contract,'development','best_internal');del nets,opts,scheds;gc.collect();torch.cuda.empty_cache()
        state('ANALYZING_DEVELOPMENT',active_process=True,pid=os.getpid())
        completed=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-I','-B',str(HERE/'analyze_development.py')],cwd=ROOT,check=False)
        assert completed.returncode==0,'Training complete; development analysis failed. Do not retrain.'
        state('COMPLETE_PENDING_INDEPENDENT_AUDIT',active_process=False,pid=None,completed_utc=utc(),epoch=8)
        print('R34_COMPLETE_PENDING_INDEPENDENT_AUDIT',flush=True)
    except BaseException as exc:
        state('RUN_ERROR',active_process=False,pid=None,error=repr(exc),traceback=traceback.format_exc(),latest_completed_step=position['step'],last_checkpoint=str(last));raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    try:main(args.resume)
    except AlreadyRunning:raise
    except BaseException as exc:state('RUN_ERROR',active_process=False,pid=None,error=repr(exc),traceback=traceback.format_exc());raise
