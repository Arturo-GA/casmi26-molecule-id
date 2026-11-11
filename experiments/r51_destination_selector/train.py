"""Matched objective experiment. Only A outcomes enter checkpoint selection."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from learning import *

def main():
    assert not (HERE/'TRAINING_COMPLETE.json').exists();settings();disk()
    for p,h in read(HERE/'TRAINING_FREEZE.json')['files'].items():assert sha(ROOT/p)==h,p
    fit=Fit();A=Panel('A');batches=math.ceil(fit.n/64);total=batches*16;warmup=int(total*.05);start=time.monotonic();history=[];selected={a:{} for a in ARMS}
    def schedule(step):
        if step<warmup:return (step+1)/warmup
        return .1+.9*.5*(1+math.cos(math.pi*min(1,(step-warmup)/max(1,total-warmup))))
    for seed in SEEDS:
        nets={};opts={};sched={};best={}
        for arm in ARMS:
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);net=Gate(arm).cuda();nets[arm]=net;opts[arm]=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01,foreach=False);sched[arm]=torch.optim.lr_scheduler.LambdaLR(opts[arm],schedule)
        def evaluate(epoch):
            reports={}
            for arm,net in nets.items():
                w=A.weights(net);metrics=A.metrics(w);avg=metrics.mean(0);base=A.baseline.mean(0)
                if epoch==0:np.testing.assert_allclose(metrics,A.baseline,rtol=0,atol=1e-12)
                improved=bool(epoch==0 or (avg[1]>=base[1]-.01 and avg[3]>=base[3]-.005 and avg[0]>best[arm]['mrr25']+1e-12))
                if improved:
                    path=HERE/f'models/{seed}_{arm}_best.pt';best[arm]=dict(epoch=epoch,mrr25=float(avg[0]),metrics=summary(metrics));checkpoint(path,dict(seed=seed,arm=arm,epoch=epoch,model=net.state_dict(),selected_on='A_only',training_freeze_sha256=sha(HERE/'TRAINING_FREEZE.json')));np.savez_compressed(HERE/f'evaluation/A_{seed}_{arm}_selected.npz',weights=w,metrics=metrics)
                reports[arm]=dict(metrics=summary(metrics),selected=improved,best=best[arm])
            history.append(dict(seed=seed,epoch=epoch,arms=reports));save(HERE/'A_history.json',history)
            if seed==510 and epoch==1 and (HERE/'LOGGING_REPAIR.json').exists():
                archive=HERE/'checks/json_boolean_issue';matched=0;epoch_one=0
                for arm in ARMS:
                    name=f'{seed}_{arm}_best.pt';old=torch.load(archive/'models'/name,map_location='cpu',weights_only=True);new=torch.load(HERE/'models'/name,map_location='cpu',weights_only=True);assert old['epoch']==new['epoch']
                    for key in old['model']:assert torch.equal(old['model'][key],new['model'][key]),(arm,key)
                    oldpred=loadz(archive/f'evaluation/A_{seed}_{arm}_selected.npz');newpred=loadz(HERE/f'evaluation/A_{seed}_{arm}_selected.npz')
                    for key in oldpred:np.testing.assert_array_equal(oldpred[key],newpred[key])
                    matched+=1;epoch_one+=int(old['epoch']==1)
                save(HERE/'PREFIX_REPLAY_REVIEW.json',dict(utc=utc(),status='AVAILABLE_PREFIX_ARTIFACTS_MATCH_EXACTLY',selected_models_matched=matched,selected_epoch_one_models=epoch_one,paired_steps_replayed=30,old_optimizer_state_unavailable=True,no_preparation_or_public_model_repeat=True))
        evaluate(0);step=0
        for epoch in range(1,17):
            order=np.random.default_rng(seed*100+epoch).permutation(fit.n);losses={arm:0. for arm in ARMS}
            for lo in range(0,fit.n,64):
                batch=fit.batch(order[lo:lo+64],seed*100000+step)
                for arm,net in nets.items():
                    torch.manual_seed(seed*100000+step);torch.cuda.manual_seed_all(seed*100000+step);net.train();opts[arm].zero_grad(set_to_none=True);w=net(batch['features'],batch['valid']);loss=fit.loss(w,batch,arm);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opts[arm].step();sched[arm].step();losses[arm]+=float(loss.detach())
                step+=1
            evaluate(epoch);done=SEEDS.index(seed)*total+step;elapsed=time.monotonic()-start;state('TRAINING_TARGET_SELECTORS',active_process=True,pid=os.getpid(),seed=seed,epoch=epoch,step=done,total_steps=len(SEEDS)*total,eta_minutes=elapsed/max(done,1)*(len(SEEDS)*total-done)/60);log('EPOCH',seed=seed,epoch=epoch,step=done,losses={k:v/batches for k,v in losses.items()},best=best)
        assert step==total
        for arm in ARMS:
            path=HERE/f'models/{seed}_{arm}_best.pt';selected[arm][str(seed)]=dict(**best[arm],path=path.relative_to(ROOT).as_posix(),sha256=sha(path))
        checkpoint(HERE/f'models/{seed}_last.pt',dict(seed=seed,epoch=16,models={a:n.state_dict() for a,n in nets.items()},optimizers={a:o.state_dict() for a,o in opts.items()},schedulers={a:s.state_dict() for a,s in sched.items()}));del nets,opts,sched;torch.cuda.empty_cache()
    save(HERE/'SELECTION_FREEZE.json',dict(utc=utc(),arms=selected,primary='public_context',selected_on='A_only',training_freeze_sha256=sha(HERE/'TRAINING_FREEZE.json'),B_used_for_selection=False,outer_used_for_selection=False))
    result=dict(utc=utc(),status='MATCHED_TRAINING_COMPLETE',minutes=(time.monotonic()-start)/60,fit_queries=fit.n,seeds=list(SEEDS),arms=list(ARMS),epochs=16,paired_steps=total*len(SEEDS),optimizer_updates=total*len(SEEDS)*len(ARMS),cpu_threads=torch.get_num_threads(),peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3)
    save(HERE/'TRAINING_COMPLETE.json',result);state('TRAINED_READY_FOR_B_SCREEN',active_process=False,pid=None);log('TRAINING_COMPLETE',**result)

if __name__=='__main__':main()
