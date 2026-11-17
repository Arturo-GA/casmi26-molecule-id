"""One synthetic CUDA allocation probe; no datasets, labels or fitted weights."""
import os,time
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
WALL0=time.monotonic();CPU0=time.process_time()
import ctypes,math,threading,json
from pathlib import Path
import torch
from common import HERE,SEED,limits_module,save,sha
from model import RelationModel
CAP=8*1024**3;PRIOR_GPU_WALL_UPPER=21.;CUDA0=None
def available():
    class Mem(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total_phys','avail_phys','total_page','avail_page','total_virtual','avail_virtual','avail_extended')]
    m=Mem();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return int(m.avail_phys)
def main():
    global CUDA0
    assert available()>=12*1024**3
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t];assert k.SetProcessAffinityMask(k.GetCurrentProcess(),2)
    limits=limits_module();limits.MEMORY_LIMIT=CAP;control=limits.resource_limits();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    records=[];state={'status':'INCOMPLETE','real_data_read':False,'optimizer_steps':0,'controls':control,'pid':os.getpid(),'available_physical_before':available()}
    done=threading.Event()
    def watchdog():
        while not done.wait(.2):
            if time.monotonic()-WALL0>90:os._exit(124)
    threading.Thread(target=watchdog,daemon=True).start()
    def record(stage):
        m=limits.memory();m.update(stage=stage,cuda_peak_allocated=torch.cuda.max_memory_allocated() if CUDA0 else 0,cuda_peak_reserved=torch.cuda.max_memory_reserved() if CUDA0 else 0);records.append(m)
    try:
        record('framework_imported');CUDA0=time.monotonic();torch.cuda.init();record('cuda_initialized');torch.manual_seed(SEED)
        model=RelationModel('FULL').cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4);record('model_created')
        n=96;b=64;mz=torch.linspace(50,700,n,dtype=torch.float64,device='cuda').repeat(b,1);i=torch.rand(b,n,device='cuda');i/=i.sum(1,keepdim=True)
        mask=torch.ones(b,n,dtype=torch.bool,device='cuda');p=torch.full((b,),750.,dtype=torch.float64,device='cuda');a=torch.zeros(b,15,device='cuda');a[:,8]=1
        out=model(mz,i,mask,mz+.007,i,mask,p,p+7,a);out.square().mean().backward();torch.cuda.synchronize();record('synthetic_train_batch64_backward')
        # Adam's two moment buffers are allocation-only here; no parameter update.
        moments=[torch.zeros_like(param) for param in model.parameters() for _ in range(2)]
        model.eval()
        with torch.no_grad():
            h,g=model.peak_encoder(mz,i,mask,p);q=lambda x:x.repeat((4,)+(1,)*(x.ndim-1))
            model.pair_from_encoded(q(mz),q(i),q(mask),q(h),q(g),q(mz+.007),q(i),q(mask),q(h),q(g),q(p),q(p+7),q(a))
        torch.cuda.synchronize();record('synthetic_cached_pair_batch256')
        observed=max(m['peak_private_commit_bytes'] for m in records)
        selected=math.ceil(observed*1.25/(1024**3))*1024**3
        assert selected<=CAP;state.update(status='PASS',selected_host_commit_cap_bytes=selected,observed_peak_private_commit_bytes=observed,cap_rule='ceil_GiB(1.25*observed_peak_private_commit)',available_physical_after=available())
    except BaseException as exc:state['error_type']=type(exc).__name__
    finally:
        state.update(records=records,wall_seconds=time.monotonic()-WALL0,cpu_seconds=time.process_time()-CPU0,
                     gpu_wall_seconds=time.monotonic()-CUDA0 if CUDA0 else 0.,prior_attempt_gpu_wall_upper_seconds=PRIOR_GPU_WALL_UPPER)
        state['cumulative_gpu_wall_upper_seconds']=PRIOR_GPU_WALL_UPPER+math.ceil(state['gpu_wall_seconds'])
        save(HERE/'GPU_MEMORY_PROBE.json',state);done.set();print(state['status'])
if __name__=='__main__':main()
