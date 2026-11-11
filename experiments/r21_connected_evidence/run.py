"""R21 local CUDA pilot. Explicit preflight and one production run, no submissions."""
from common import *
import argparse, time
from gpu_features import Data, FEATURES, setup, score, torch

def verify_inputs():
    m=read(HERE/'inputs/manifest.json')
    assert sha(HERE/'PROTOCOL.txt')==m['protocol_sha256']
    for name,digest in m['input_hashes'].items():assert sha(HERE/'inputs'/name)==digest,name
    for name in ('common.py','prepare.py','graph_fragments.py'):assert sha(HERE/name)==m['code'][name],name
    return m

def preflight(data):
    with np.load(HERE/'checks/cpu_reference.npz') as z:ref={k:z[k] for k in z.files}
    got=[];control=[]
    for start in range(0,len(ref['indices']),8):
        a,b=score(data,ref['indices'][start:start+8]);got.extend(a);control.extend(b)
    got=np.array(got);control=np.array(control)
    np.testing.assert_allclose(got,ref['features'],atol=2e-10,rtol=0)
    np.testing.assert_allclose(control,ref['control'],atol=2e-10,rtol=0)
    # Different batch width and input order must preserve each result.
    rev=ref['indices'][::-1];again=[];again_control=[]
    for start in range(0,len(rev),7):
        a,b=score(data,rev[start:start+7]);again.extend(a);again_control.extend(b)
    np.testing.assert_allclose(np.array(again)[::-1],got,atol=2e-10,rtol=0)
    np.testing.assert_allclose(np.array(again_control)[::-1],control,atol=2e-10,rtol=0)
    # The structural control must keep every independent peak coverage/quality value.
    np.testing.assert_array_equal(got[:,[0,1,5,6,7,8,9,10,11]],control[:,[0,1,5,6,7,8,9,10,11]])
    ix=np.random.default_rng(21082).choice(data.n,min(128,data.n),replace=False)
    torch.cuda.synchronize();start=time.monotonic()
    for j in range(0,len(ix),8):score(data,ix[j:j+8])
    torch.cuda.synchronize();elapsed=time.monotonic()-start
    report=dict(status='PASS',utc=utc(),gpu=torch.cuda.get_device_name(0),torch_version=torch.__version__,cpu_gpu_pairs=len(got),independent_scalar_comparisons=int(got.size*2),max_absolute_error=float(max(np.abs(got-ref['features']).max(),np.abs(control-ref['control']).max())),batch_and_order_invariance=True,control_preserves_mass_matching=True,benchmark_pairs=len(ix),benchmark_seconds=elapsed,estimated_full_seconds=elapsed/len(ix)*data.n*1.5,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,labels_read=False,
        hashes={name:sha(HERE/name) for name in ('common.py','gpu_features.py','run.py','checks/cpu_reference.npz','inputs/manifest.json')})
    save(HERE/'checks/gpu_preflight.json',report);print(json.dumps(report,indent=2),flush=True)
    return report

def run(data):
    pf=read(HERE/'checks/gpu_preflight.json');assert pf['status']=='PASS'
    for name,digest in pf['hashes'].items():assert sha(HERE/name)==digest,name
    assert pf['estimated_full_seconds']<7200,'Benchmark exceeds preregistered compute budget'
    lock=HERE/'RUN.lock'
    with lock.open('x',encoding='utf-8') as f:f.write(json.dumps(dict(pid=os.getpid(),utc=utc(),action='One local feature pass; no Kaggle/submission')))
    save(HERE/'run_manifest.json',dict(utc=utc(),code_hashes={p.name:sha(p) for p in HERE.glob('*.py')},input_manifest_sha256=sha(HERE/'inputs/manifest.json'),gpu_preflight_sha256=sha(HERE/'checks/gpu_preflight.json'),protocol_sha256=sha(HERE/'PROTOCOL.txt'),labels_read=False))
    state=dict(status='RUNNING_GPU_FEATURES',pid=os.getpid(),utc=utc(),gpu=torch.cuda.get_device_name(0),pairs_total=data.n,pairs_completed=0,estimated_compute_seconds=pf['estimated_full_seconds'],local_only=True,retrospective=True)
    save(HERE/'state.json',state);print(json.dumps(state),flush=True)
    start=time.monotonic();real=np.zeros((data.n,len(FEATURES)));control=np.zeros_like(real)
    (HERE/'results/chunks').mkdir(parents=True,exist_ok=True)
    for block in range(0,data.n,512):
        if time.monotonic()-start>7200:raise TimeoutError('R21 preregistered runtime budget exceeded')
        stop=min(block+512,data.n)
        for j in range(block,stop,8):
            end=min(j+8,stop);a,b=score(data,np.arange(j,end));real[j:end]=a;control[j:end]=b
        np.savez_compressed(HERE/f'results/chunks/{block:06d}_{stop:06d}.npz',start=block,stop=stop,features=real[block:stop],control=control[block:stop])
        state.update(pairs_completed=stop,elapsed_seconds=time.monotonic()-start,last_update_utc=utc());save(HERE/'state.json',state)
        print('R21 GPU',stop,'/',data.n,'seconds',round(state['elapsed_seconds'],1),flush=True)
    assert np.isfinite(real).all() and np.isfinite(control).all()
    np.testing.assert_array_equal(real[:,[0,1,5,6,7,8,9,10,11]],control[:,[0,1,5,6,7,8,9,10,11]])
    np.savez_compressed(HERE/'results/features.npz',features=real,control=control,pair_q=data.q['pair_q'],pair_c=data.q['pair_c'],feature_names=FEATURES)
    state.update(status='FEATURES_COMPLETE_AWAITING_DIAGNOSTIC',finished_utc=utc(),elapsed_seconds=time.monotonic()-start,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,features_sha256=sha(HERE/'results/features.npz'))
    save(HERE/'state.json',state);print(json.dumps(state,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');parser.add_argument('--run',action='store_true');args=parser.parse_args();assert args.preflight!=args.run
    verify_inputs();setup();data=Data()
    if args.preflight:preflight(data)
    else:run(data)
