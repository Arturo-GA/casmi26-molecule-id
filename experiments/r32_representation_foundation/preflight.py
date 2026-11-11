"""Bounded R32 engineering preflight. These weights are NOT an R33 trained model."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,random,traceback,hashlib,gc
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from foundation_model import SpectrumFoundation,make_blocks
from training_io import TrainingData,IdentityEpochSampler,multitask_loss

torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)


def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())

def set_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])

def parameter_hash(model):
    d=hashlib.sha256()
    for k,v in model.state_dict().items():d.update(k.encode());d.update(v.detach().cpu().contiguous().numpy().tobytes())
    return d.hexdigest()


def main(attempt):
    folder=HERE/f'checks/preflight_attempt{attempt}';assert not folder.exists();folder.mkdir(parents=True)
    previous=sum(read(p).get('gpu_session_seconds',0) for p in (HERE/'checks').glob('preflight_attempt*/result.json'))
    limit=1800-previous;assert limit>60,'30-minute cumulative preflight exhausted'
    result={'status':'RUNNING','utc':utc(),'attempt':attempt,'previous_gpu_seconds':previous,'technical_only':True,
            'code':{p:sha(HERE/p) for p in ['foundation_model.py','training_io.py','preflight.py']}}
    gpu_start=None
    def report(stage,**values):
        result[stage]=values;save(folder/'result.json',result)
        print(stage,json.dumps(values),flush=True)
    def budget():
        if gpu_start is not None:assert time.monotonic()-gpu_start<limit-10,'Preflight time limit'
    try:
        assert read(HERE/'checks/input_audit.json')['status']=='PASS_INPUT_AUDIT'
        check_disk();data=TrainingData(HERE/'data');seed_all(32001)
        model=SpectrumFoundation(properties=len(data.stats['property_mean']))
        count=sum(p.numel() for p in model.parameters());assert 8e6<=count<=20e6
        report('configuration',parameters=count,architecture=model.config,torch=torch.__version__,dtype='float32',
               TF32=False,deterministic=True,attention='math',cpu_threads=torch.get_num_threads(),
               cuda_device=torch.cuda.get_device_name(0),gpu_memory_cap_gib=6,confirmation_access=False)
        # Data sampler correctness, without labels or confirmation access.
        sampler=IdentityEpochSampler(data);sampler.start_epoch(0);epoch=sampler.take(sampler.n)
        assert len(epoch)==len(np.unique(data.arrays['molecule'][epoch]))==sampler.n
        assert (data.arrays['role'][epoch]==0).all();sampler.start_epoch(1);epoch2=sampler.take(sampler.n)
        a=epoch[np.argsort(data.arrays['molecule'][epoch])];b=epoch2[np.argsort(data.arrays['molecule'][epoch2])]
        report('sampler',identities=sampler.n,no_replacement=True,views_rotated=int((a!=b).sum()),
               epoch_definition='one spectrum per fit identity, rotating retained views')
        # One short real spectrum: CPU/GPU parity, no mixed precision.
        short=int(data.fit[np.argmin(abs(data.lengths[data.fit]-80))]);cpu_batch,_=data.batch([short])
        model.eval()
        with torch.no_grad():cpu_out=model(cpu_batch)['fingerprint_logits'].clone()
        gpu_start=time.monotonic();torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)
        model=model.cuda();torch.cuda.reset_peak_memory_stats()
        gpu_batch={k:v.cuda() for k,v in cpu_batch.items()}
        with torch.no_grad():gpu_out=model(gpu_batch)['fingerprint_logits'].cpu()
        err=(cpu_out-gpu_out).abs().max().item();torch.testing.assert_close(cpu_out,gpu_out,rtol=2e-4,atol=2e-4)
        report('cpu_gpu_parity',max_absolute_difference=err,passed=True)
        # Neither order nor attached labels/IDs can change the predictor.
        x=data.spectra([short])[0];conditions=np.array(data.arrays['conditions'][[short]])
        args=(conditions,data.arrays['adduct'][[short]],data.arrays['instrument'][[short]])
        perm=make_blocks([x[::-1]],*args,device='cuda')
        perm['forbidden_target']=torch.ones(1,4096,device='cuda')*999
        with torch.no_grad():order_out=model(perm)['fingerprint_logits'].cpu()
        assert torch.equal(gpu_out,order_out)
        # Hidden mass also changes block assignment unless sorting explicitly ignores it.
        long_idx=int(data.fit[np.argmin(abs(data.lengths[data.fit]-700))]);x=data.spectra([long_idx])[0]
        hm=np.zeros((len(x),2),bool);hm[::3,0]=True;hm[1::3,1]=True
        altered=x.copy();altered[hm[:,0],0]+=137.123;altered[hm[:,1],1]*=.37
        args=(data.arrays['conditions'][[long_idx]],data.arrays['adduct'][[long_idx]],data.arrays['instrument'][[long_idx]])
        original=make_blocks([x],*args,device='cuda',hidden_masks=[hm],layout_seed=32)
        changed=make_blocks([altered],*args,device='cuda',hidden_masks=[hm],layout_seed=32)
        assert torch.equal(model.visible_features(original),model.visible_features(changed))
        for k in ['block_sample','block_order','block_counts','peak_mask','hide_mass','hide_intensity']:
            assert torch.equal(original[k],changed[k]),k
        with torch.no_grad():torch.testing.assert_close(model(original)['representation'],model(changed)['representation'],rtol=0,atol=0)
        report('input_contract',peak_order_invariant=True,extraneous_labels_ignored=True,
               masked_values_cannot_leak_via_neutral_loss_or_layout=True)
        del original,changed,perm,cpu_out,gpu_out,order_out
        # Known synthetic signal: identical precursor/acquisition, four different peak sets.
        # Technical memorization only; does NOT measure chemical accuracy or generalization.
        seed_all(32002);spectra=[]
        for cls in range(4):
            masses=np.arange(8,dtype=np.float32)*3.2+70+cls*61
            spectra.append(np.stack([masses,np.array([1,.8,.7,.6,.5,.4,.3,.2],np.float32)],-1))
        synth=make_blocks(spectra,np.tile([.3,.4,0,1,1/3,1],(4,1)),np.zeros(4,int),np.ones(4,int),device='cuda')
        labels=torch.arange(4,device='cuda');head=nn.Linear(model.width,4).cuda()
        opt=torch.optim.AdamW(list(model.parameters())+list(head.parameters()),lr=3e-4,weight_decay=.01,foreach=False)
        model.train();head.train();synthetic_losses=[];synthetic_start=time.monotonic()
        for step in range(120):
            budget();opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(head(model(synth)['representation']),labels);assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters()),1.)
            opt.step();synthetic_losses.append(float(loss))
        model.eval();head.eval()
        with torch.no_grad():
            predicted=head(model(synth)['representation']).argmax(1)
            swapped=make_blocks(spectra[1:]+spectra[:1],np.tile([.3,.4,0,1,1/3,1],(4,1)),np.zeros(4,int),np.ones(4,int),device='cuda')
            swapped_pred=head(model(swapped)['representation']).argmax(1)
        accuracy=float((predicted==labels).float().mean());swap_accuracy=float((swapped_pred==labels).float().mean())
        assert accuracy==1 and swap_accuracy==0 and torch.equal(swapped_pred,predicted.roll(-1))
        report('synthetic_signal',steps=120,first10_loss=float(np.mean(synthetic_losses[:10])),last10_loss=float(np.mean(synthetic_losses[-10:])),
               training_accuracy=accuracy,accuracy_after_spectrum_swap=swap_accuracy,seconds=time.monotonic()-synthetic_start,
               interpretation='plumbing/memorization only; no evidence of chemical generalization')
        del head,opt,synth,swapped;gc.collect();torch.cuda.empty_cache()
        # Fresh initialization after technical synthetic training.
        seed_all(32003);model=SpectrumFoundation(properties=len(data.stats['property_mean'])).cuda()
        model.train();opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01,foreach=False)
        sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:1/(1+step*.01))
        real=data.fit[np.argsort(abs(data.lengths[data.fit]-80),kind='stable')[:4]]
        real_b,real_t=data.batch(real,device='cuda',masked=True,seed=32003,require_fit=True)
        trace=[];gradient_groups={};real_start=time.monotonic()
        for step in range(24):
            budget();opt.zero_grad(set_to_none=True);out=model(real_b,decode_masked=True)
            loss,parts=multitask_loss(out,real_b,real_t,data.stats);assert torch.isfinite(loss)
            loss.backward()
            for name,param in model.named_parameters():
                if param.grad is not None:
                    assert torch.isfinite(param.grad).all(),name
                    gradient_groups[name.split('.')[0]]=max(gradient_groups.get(name.split('.')[0],0.),float(param.grad.norm()))
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();sched.step()
            trace.append({k:float(v.detach()) for k,v in parts.items()})
        assert sum(trace[-1].values())<sum(trace[0].values())
        for group in ['peak_input','local','global_','fingerprint','properties','mask_decoder','mask_mass','mask_intensity']:
            assert gradient_groups.get(group,0)>0,group
        report('real_batch_learning',queries=4,steps=24,initial=trace[0],final=trace[-1],gradient_norm_max_by_group=gradient_groups,
               seconds=time.monotonic()-real_start,interpretation='small-batch fitting only')
        pair_b,pair_t=data.batch(np.tile(real,2),device='cuda',masked=True,seed=32004,require_fit=True)
        opt.zero_grad(set_to_none=True);pair_out=model(pair_b,decode_masked=False)
        pair_loss,pair_parts=multitask_loss(pair_out,pair_b,pair_t,data.stats,structural=False,masked=False,contrast=True)
        pair_loss.backward();retrieval_grad=sum(float(p.grad.norm()) for p in model.retrieval.parameters() if p.grad is not None)
        assert torch.isfinite(pair_loss) and retrieval_grad>0
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();sched.step()
        report('retrieval_gradient',positive_pairs='duplicated real views for technical check only',loss=float(pair_loss.detach()),gradient_norm=retrieval_grad)
        del pair_b,pair_t,pair_out,pair_loss,pair_parts
        # Exact resume with nonzero dropout and all optimizer/scheduler/RNG/sampler state.
        sampler=IdentityEpochSampler(data);sampler.start_epoch(3);sampler.take(7)
        checkpoint=folder/'technical_only_resume.pt'
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                        rng=rng_state(),sampler=sampler.state_dict(),technical_only=True),checkpoint)
        def resume_steps():
            values=[];rows_used=[]
            for _ in range(2):
                budget();rows=sampler.take(2);rows_used.extend(rows.tolist());maskseed=int(np.random.randint(1000000))+random.randint(0,1000)
                batch,targets=data.batch(rows,device='cuda',masked=True,seed=maskseed,require_fit=True)
                opt.zero_grad(set_to_none=True);out=model(batch,decode_masked=True)
                loss,_=multitask_loss(out,batch,targets,data.stats);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step();sched.step();values.append(float(loss.detach()))
            return values,rows_used,parameter_hash(model),sched.state_dict(),sampler.state_dict(),rng_state()
        continuous=resume_steps();saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);sched.load_state_dict(saved['scheduler'])
        sampler.load_state_dict(saved['sampler']);set_rng(saved['rng']);del saved
        resumed=resume_steps()
        assert continuous[:5]==resumed[:5]
        assert torch.equal(continuous[5]['torch'],resumed[5]['torch'])
        assert all(torch.equal(a,b) for a,b in zip(continuous[5]['cuda'],resumed[5]['cuda']))
        report('exact_resume',bitwise_parameter_match=True,losses=continuous[0],row_indices=continuous[1],
               optimizer_scheduler_rng_sampler_restored=True,checkpoint_sha256=sha(checkpoint),checkpoint_bytes=checkpoint.stat().st_size)
        del real_b,real_t,out,continuous,resumed;gc.collect();torch.cuda.empty_cache()
        # End-to-end FP32 throughput, including collation, masked heads and backward.
        benchmarks=[];fit_lengths=data.lengths[data.fit]
        def benchmark(rows,name,repeats):
            budget();torch.cuda.reset_peak_memory_stats();durations=[];blocks=0;peaks=0
            for rep in range(repeats):
                torch.cuda.synchronize();t=time.monotonic()
                batch,targets=data.batch(rows,device='cuda',masked=True,seed=32010+rep,require_fit=True)
                blocks=len(batch['peaks']);peaks=int(batch['peak_mask'].sum())
                opt.zero_grad(set_to_none=True);out=model(batch,decode_masked=True)
                loss,_=multitask_loss(out,batch,targets,data.stats);assert torch.isfinite(loss)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                torch.cuda.synchronize();durations.append(time.monotonic()-t);budget()
            value=dict(name=name,queries=len(rows),peaks=peaks,blocks=blocks,seconds=durations,
                       median_seconds=float(np.median(durations)),allocated_peak_gib=torch.cuda.max_memory_allocated()/1024**3,
                       reserved_peak_gib=torch.cuda.max_memory_reserved()/1024**3)
            benchmarks.append(value);report('benchmark_'+name,**value)
        for quantile,name,batchsize in [(.5,'median',8),(.9,'p90',4),(.99,'p99',1)]:
            target=np.quantile(fit_lengths,quantile);rows=data.fit[np.argsort(abs(fit_lengths-target),kind='stable')[:batchsize]]
            benchmark(rows,name,5)
        worst=int(data.fit[np.argmax(fit_lengths)]);benchmark(np.array([worst]),'maximum',1)
        # A deterministic identity-uniform sample, without excluding long spectra.
        sampler.start_epoch(0);random_rows=sampler.take(256);random_start=time.monotonic();random_batches=0
        maxblocks=64;current=[];current_blocks=0
        for r in random_rows:
            blocks=int((data.lengths[r]+127)//128)
            if current and (len(current)==8 or current_blocks+blocks>maxblocks):
                benchmark(np.array(current),f'random_{random_batches:02d}',1);random_batches+=1;current=[];current_blocks=0
            current.append(int(r));current_blocks+=blocks
        if current:benchmark(np.array(current),f'random_{random_batches:02d}',1);random_batches+=1
        random_seconds=sum(x['median_seconds'] for x in benchmarks if x['name'].startswith('random_'))
        benchmark_only_overhead=time.monotonic()-random_start-random_seconds
        report('throughput',random_queries=256,batches=random_batches,seconds=random_seconds,
               seconds_per_query=random_seconds/256,reporting_overhead_seconds=benchmark_only_overhead,
               fit_identities=sampler.n,fit_spectra=len(data.fit),identity_epoch_hours=(random_seconds/256)*sampler.n/3600,
               record_pass_hours=(random_seconds/256)*len(data.fit)/3600,
               caution='local GPU estimate; 256 sampled queries; Kaggle timing not measured; objective includes more heads than R33')
        result['status']='PASS_PREFLIGHT';result['architecture']=model.config
        result['gpu_session_seconds']=time.monotonic()-gpu_start
        result['gpu_cumulative_seconds']=previous+result['gpu_session_seconds'];result['completed_utc']=utc()
        result['peak_allocated_gib']=max(x['allocated_peak_gib'] for x in benchmarks)
        result['peak_reserved_gib']=max(x['reserved_peak_gib'] for x in benchmarks)
        result['benchmarks']=benchmarks;result['fit_data_manifest_sha256']=sha(HERE/'prepared_manifest.json')
        save(folder/'result.json',result);save(HERE/'checks/preflight.json',result)
        state('PREFLIGHT_PASSED',active_process=False,parameters=count,gpu_cumulative_seconds=result['gpu_cumulative_seconds'])
        print('PASS_PREFLIGHT',json.dumps(result['throughput']),flush=True)
    except BaseException as exc:
        result.update(status='PREFLIGHT_ERROR',error=repr(exc),traceback=traceback.format_exc(),completed_utc=utc(),
                      gpu_session_seconds=0 if gpu_start is None else time.monotonic()-gpu_start)
        save(folder/'result.json',result);state('PREFLIGHT_ERROR',active_process=False,error=repr(exc),traceback=traceback.format_exc())
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--attempt',type=int,required=True);args=p.parse_args();main(args.attempt)
