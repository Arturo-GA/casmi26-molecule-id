"""Train four fixed-budget readers; choose epochs on an internal scaffold holdout."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe_common import *
import numpy as np,torch,traceback,gc,copy
from reader import LinearReader,selection_metrics

def snapshot(model,opt,arm,epoch,mean,std,stats,score):
    return dict(arm=arm,epoch=epoch,model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
        optimizer=opt.state_dict(),mean=mean,std=std,stats=stats,score=score,
        run_freeze_sha256=sha(HERE/'RUN_FREEZE.json'),backbone_updated=False)

def atomic_torch(path,value):
    path=Path(path);temp=path.with_suffix('.tmp');torch.save(value,temp);os.replace(temp,path)

def main():
    assert not (HERE/'readers_trained.json').exists();start=time.monotonic();cfg=read(HERE/'config.json')
    freeze=read(HERE/'RUN_FREEZE.json')
    for name,digest in freeze['files'].items():assert sha(HERE/name)==digest,name
    assert read(HERE/'extracted.json')['model_hashes_unchanged']
    torch_settings(torch);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    stats=read(HERE/'inputs/target_statistics.json');split=np.load(HERE/'inputs/split.npy');cut=int((split<2).sum());nfit=int((split==0).sum())
    assert nfit==32768 and cut==36864 and (split[:nfit]==0).all() and (split[nfit:cut]==1).all()
    bits=np.load(HERE/'inputs/fingerprints.npy',mmap_mode='r')
    target_fp=torch.as_tensor(np.unpackbits(bits[:cut],axis=1),device='cuda',dtype=torch.float32)
    original=np.load(HERE/'inputs/properties.npy',mmap_mode='r')[:cut]
    prop=(np.log1p(original)-np.array(stats['property_mean']))/np.array(stats['property_std'])
    target_prop=torch.tensor(prop,device='cuda',dtype=torch.float32)
    (HERE/'models').mkdir(exist_ok=True);(HERE/'checks').mkdir(exist_ok=True)
    summaries={};smoke_done=False;torch.cuda.reset_peak_memory_stats()
    for arm in cfg['arms']:
        final_path=HERE/f'models/{arm}_trained.json';assert not final_path.exists(),'Reader already trained; reconcile rather than duplicate'
        features=np.load(HERE/f'features/{arm}.npy',mmap_mode='r')
        mean=np.asarray(features[:nfit].mean(0,dtype=np.float64),np.float32)
        std=np.asarray(np.maximum(features[:nfit].std(0,dtype=np.float64),cfg['feature_std_floor']),np.float32)
        x=torch.tensor(np.asarray(features[:cut]),device='cuda',dtype=torch.float32)
        if not smoke_done:
            # Separate technical reader: check learning and trained CPU/GPU parity.
            technical=LinearReader(mean,std,stats).cuda();opt_test=torch.optim.AdamW(technical.parameters(),lr=.002,weight_decay=.01,foreach=False)
            losses=[]
            for _ in range(12):
                opt_test.zero_grad(set_to_none=True);loss,_=technical.loss(x[:128],target_fp[:128],target_prop[:128]);loss.backward()
                torch.nn.utils.clip_grad_norm_(technical.parameters(),1.,error_if_nonfinite=True);opt_test.step();losses.append(float(loss.detach()))
            assert losses[-1]<losses[0]
            technical.eval();cpu=LinearReader(mean,std,stats);cpu.load_state_dict({k:v.detach().cpu() for k,v in technical.state_dict().items()});cpu.eval()
            with torch.no_grad():
                a=technical(x[:64]);b=cpu(x[:64].cpu());errors=[]
                for left,right in zip(a,b):
                    torch.testing.assert_close(left.cpu(),right,rtol=2e-5,atol=2e-5);errors.append(float((left.cpu()-right).abs().max()))
            save(HERE/'checks/reader_preflight.json',dict(status='PASS',utc=utc(),small_batch_loss_initial=losses[0],small_batch_loss_final=losses[-1],
                cpu_gpu_max_errors=errors,technical_weights_discarded=True,no_development_targets_loaded=True))
            del technical,opt_test,cpu;gc.collect();torch.cuda.empty_cache();smoke_done=True
        model=LinearReader(mean,std,stats).cuda();opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],foreach=False)
        initial=selection_metrics(model,x[nfit:],target_fp[nfit:],target_prop[nfit:]);normalizers=np.array([initial['fp_bce'],initial['property_huber']])
        assert (normalizers>0).all();history=[dict(epoch=0,selection=initial,score=2.)]
        best_score=float('inf');arm_start=time.monotonic();steps=0
        state('TRAINING_READERS',active_process=True,pid=os.getpid(),arm=arm,epoch=0)
        for epoch in range(1,cfg['epochs']+1):
            assert time.monotonic()-start<cfg['local_cap_hours']*3600,'Reader training time budget'
            order=np.random.default_rng(cfg['seed']+epoch).permutation(nfit);model.train();totals=np.zeros(2)
            for lo in range(0,nfit,cfg['batch_size']):
                ind=torch.tensor(order[lo:lo+cfg['batch_size']],device='cuda')
                opt.zero_grad(set_to_none=True);loss,parts=model.loss(x[ind],target_fp[ind],target_prop[ind]);assert torch.isfinite(loss)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();steps+=1
                totals+=len(ind)*np.array([float(parts['weighted_fp_bce'].detach()),float(parts['property_huber'].detach())])
            totals/=nfit
            if epoch%cfg['evaluate_every_epochs']==0:
                metric=selection_metrics(model,x[nfit:],target_fp[nfit:],target_prop[nfit:])
                score=float(np.sum(np.array([metric['fp_bce'],metric['property_huber']])/normalizers))
                entry=dict(epoch=epoch,train_weighted_fp_bce=float(totals[0]),train_property_huber=float(totals[1]),selection=metric,score=score)
                history.append(entry);payload=snapshot(model,opt,arm,epoch,mean,std,stats,score)
                atomic_torch(HERE/f'models/{arm}_last.pt',payload)
                if score<best_score:
                    best_score=score;atomic_torch(HERE/f'models/{arm}_best.pt',payload)
                save(HERE/f'models/{arm}_curve.json',dict(history=history,selection_normalizers=normalizers.tolist(),development_metrics_seen=False))
                state('TRAINING_READERS',active_process=True,pid=os.getpid(),arm=arm,epoch=epoch,seconds=time.monotonic()-start)
                print(arm,json.dumps(entry),flush=True)
        chosen=min(history[1:],key=lambda entry:entry['score'])
        result=dict(arm=arm,status='TRAINED_READER',epochs=cfg['epochs'],steps=steps,fit_presentations=nfit*cfg['epochs'],
            selected_epoch=chosen['epoch'],best_internal_selection_score=best_score,seconds=time.monotonic()-arm_start,
            parameter_count=sum(p.numel() for p in model.parameters()),backbone_updated=False,
            development_labels_used_for_training=False,best_sha256=sha(HERE/f'models/{arm}_best.pt'))
        save(final_path,result);summaries[arm]=result
        del model,opt,x;gc.collect();torch.cuda.empty_cache()
    result=dict(status='READERS_TRAINED_PENDING_DEVELOPMENT_EVALUATION',utc=utc(),seconds=time.monotonic()-start,
        arms=summaries,peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,confirmation_access=False,
        code_sha256=sha(Path(__file__)),run_freeze_sha256=sha(HERE/'RUN_FREEZE.json'))
    save(HERE/'readers_trained.json',result);state('READERS_TRAINED',active_process=False,pid=None)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:state('READER_TRAINING_ERROR',active_process=False,pid=None,error=repr(exc),traceback=traceback.format_exc());raise
