"""R32 timing amendment: measure R33's two-view workload, not a learning result."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import traceback,gc
import numpy as np
import torch
from foundation_model import SpectrumFoundation
from training_io import TrainingData,IdentityEpochSampler,multitask_loss
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)


def main():
    dest=HERE/'checks/two_view_benchmark.json';assert not dest.exists()
    prior=read(HERE/'checks/preflight.json');assert prior['status']=='PASS_PREFLIGHT'
    for f,digest in prior['code'].items():assert sha(HERE/f)==digest
    spent=sum(read(p).get('gpu_session_seconds',0) for p in (HERE/'checks').glob('preflight_attempt*/result.json'))
    limit=1800-spent;result=dict(status='RUNNING',utc=utc(),technical_only=True,previous_gpu_seconds=spent,
        purpose='replace 3.7-second one-view extrapolation with identity-uniform paired-view measurement',
        code_sha256=sha(Path(__file__)),preflight_sha256=sha(HERE/'checks/preflight.json'))
    start=None
    try:
        data=TrainingData(HERE/'data');sampler=IdentityEpochSampler(data);sampler.start_epoch(7)
        first=sampler.take(8192);location=np.empty(len(data.lengths),np.int64);location[sampler.rows]=np.arange(len(sampler.rows))
        # The paired view is the next retained record of the SAME identity, wrapping.
        starts=np.searchsorted(sampler.starts,location[first],side='right')-1
        positions=location[first]-sampler.starts[starts]
        second=sampler.rows[sampler.starts[starts]+(positions+1)%sampler.counts[starts]]
        assert np.array_equal(data.arrays['molecule'][first],data.arrays['molecule'][second])
        assert (data.arrays['role'][first]==0).all() and (data.arrays['role'][second]==0).all()
        pairs=np.stack([first,second],1)
        start=time.monotonic();torch.manual_seed(32005);torch.cuda.manual_seed_all(32005)
        torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)
        model=SpectrumFoundation(**prior['architecture']).cuda();model.train()
        optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01,foreach=False)
        torch.cuda.reset_peak_memory_stats();timings=[];batch_sizes=[];blocks=[];signatures=[]
        def run(current):
            assert time.monotonic()-start<limit-20,'Cumulative 30-minute cap'
            rows=np.asarray(current,np.int64).reshape(-1);torch.cuda.synchronize();t=time.perf_counter()
            b,targets=data.batch(rows,device='cuda',masked=True,seed=32005+len(timings),require_fit=True)
            optimizer.zero_grad(set_to_none=True);out=model(b,decode_masked=True)
            loss,parts=multitask_loss(out,b,targets,data.stats,structural=False,masked=True,contrast=True)
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            torch.cuda.synchronize();timings.append(time.perf_counter()-t);batch_sizes.append(len(rows)//2);blocks.append(len(b['peaks']))
            signatures.append([float(parts[k].detach()) for k in sorted(parts)])
            if len(timings)%100==0:print('PAIRED_BENCH',sum(batch_sizes),'identities',round(sum(timings),2),'s',flush=True)
        current=[];nblocks=0
        for pair in pairs:
            n=int(np.ceil(data.lengths[pair]/128).sum())
            if current and (len(current)==16 or nblocks+n>128):run(current);current=[];nblocks=0
            current.append(pair);nblocks+=n
        if current:run(current)
        assert sum(batch_sizes)==8192
        seconds=sum(timings);rate=seconds/8192;epoch_seconds=rate*sampler.n
        # Contiguous processing windows expose warmup and throughput variation. This
        # range is descriptive, not a statistical interval or a Kaggle estimate.
        window=[]
        for lo in range(0,len(timings),64):window.append(sum(timings[lo:lo+64])/sum(batch_sizes[lo:lo+64]))
        result.update(status='PASS_TWO_VIEW_BENCHMARK',completed_utc=utc(),identities=8192,spectral_presentations=16384,
            distinct_second_records=int((first!=second).sum()),same_record_with_independent_masks=int((first==second).sum()),
            max_identities_per_batch=16,max_blocks_per_normal_batch=128,oversized_pairs_kept_whole=True,
            batches=len(timings),seconds=seconds,seconds_per_identity=rate,
            identity_epoch_seconds=epoch_seconds,identity_epoch_hours=epoch_seconds/3600,
            eight_identity_epochs_hours=epoch_seconds*8/3600,window_seconds_per_identity=window,
            view_count_per_identity_epoch=2,all_peaks_preserved=True,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
            gpu_session_seconds=time.monotonic()-start,gpu_cumulative_seconds=spent+time.monotonic()-start,
            step_seconds=timings,step_identities=batch_sizes,step_blocks=blocks,
            task_losses_diagnostic_only=signatures[:3]+signatures[-3:],
            checkpoint_saved=False,confirmation_access=False,training_initialization='fresh technical benchmark, discarded',
            fp32=True,cpu_threads=1,kaggle_timing_measured=False)
        save(dest,result);state('TWO_VIEW_BENCHMARK_PASSED',active_process=False,gpu_cumulative_seconds=result['gpu_cumulative_seconds'])
        print(json.dumps({k:v for k,v in result.items() if k not in ['step_seconds','step_identities','step_blocks','window_seconds_per_identity']},indent=2),flush=True)
    except BaseException as exc:
        result.update(status='TWO_VIEW_BENCHMARK_ERROR',error=repr(exc),traceback=traceback.format_exc(),
                      gpu_session_seconds=0 if start is None else time.monotonic()-start)
        save(dest,result);state('TWO_VIEW_BENCHMARK_ERROR',active_process=False,error=repr(exc));raise


if __name__=='__main__':main()
