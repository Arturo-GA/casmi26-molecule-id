"""Fresh three-arm fitting and full-bank scoring. Never opens evaluation labels."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import argparse,gc,hashlib,threading,sys
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from pathlib import Path
import numpy as np
import torch
from common import HERE,DATA,SEED,Inputs,sha,save,read,controls,limits_module,hash_sample
from model import RelationModel

# Technical resource repair; original common/model/protocol remain byte-identical.
import ctypes,json,traceback
import common as _common
RUN=Path(__file__).resolve().parent
REPAIR=read(RUN/'TECHNICAL_AMENDMENT.json')
PRIOR_GPU=float(REPAIR['prior_gpu_wall_upper_seconds'])
_LIMITS=limits_module()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(65536),b''):h.update(block)
    return h.hexdigest()
_common.sha=sha
def limits_module():return _LIMITS
def controls():
    class Mem(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total_phys','avail_phys','total_page','avail_page','total_virtual','avail_virtual','avail_extended')]
    m=Mem();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    assert m.avail_phys>=REPAIR['physical_available_required_bytes']
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t];assert k.SetProcessAffinityMask(k.GetCurrentProcess(),2)
    _LIMITS.MEMORY_LIMIT=REPAIR['host_commit_cap_bytes'];return _LIMITS.resource_limits()


STEPS=2000;BATCH=64;SCORE_BATCH=256;ENCODE_BATCH=128;GPU_CAP=1800.
CUDA0=None
def guard():
    if CUDA0 is not None and time.monotonic()-CUDA0+PRIOR_GPU>=GPU_CAP-15:raise TimeoutError('GPU wall budget')
def watch(done):
    while not done.wait(.2):
        if CUDA0 is not None and time.monotonic()-CUDA0+PRIOR_GPU>=GPU_CAP:
            save(RUN/'GPU_WATCHDOG.json',{'status':'INCOMPLETE','wall_seconds_since_first_cuda':time.monotonic()-CUDA0,'pid':os.getpid()});os._exit(124)
def tensor(a,dtype=None):return torch.as_tensor(np.asarray(a),device='cuda',dtype=dtype)
def batch(inputs,q,r,acq):
    return (tensor(inputs.mz[q]),tensor(inputs.intensity[q]),tensor(inputs.mask[q]),
            tensor(inputs.mz[r]),tensor(inputs.intensity[r]),tensor(inputs.mask[r]),
            tensor(inputs.precursor[q]),tensor(inputs.precursor[r]),tensor(inputs.acquisition_meta[acq],torch.float32))
def train_views(inputs,examples,index,rng):
    q=[];r=[]
    for i in index:
        a=int(examples['acquisition'][i]);left=inputs.node_views[int(examples['left'][i]),a];right=inputs.node_views[int(examples['right'][i]),a]
        q.append(left[int(rng.integers(len(left)))]);r.append(right[int(rng.integers(len(right)))])
    return np.asarray(q),np.asarray(r),examples['acquisition'][index]
def seeded(arm):
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    return RelationModel(arm).cuda()
def benchmark(inputs,examples,bank):
    """Fixed training-only timing. No fitted parameter is retained."""
    rng=np.random.default_rng(SEED);indices=hash_sample(len(examples['left']),BATCH)
    indices=np.resize(indices,BATCH);q,r,a=train_views(inputs,examples,indices,rng);args=batch(inputs,q,r,a)
    model=seeded('FULL');target=torch.zeros(BATCH,device='cuda')
    for _ in range(3):model.zero_grad(set_to_none=True);torch.nn.functional.binary_cross_entropy_with_logits(model(*args),target).backward()
    torch.cuda.synchronize();start=time.monotonic()
    for _ in range(12):model.zero_grad(set_to_none=True);torch.nn.functional.binary_cross_entropy_with_logits(model(*args),target).backward()
    torch.cuda.synchronize();full_step=(time.monotonic()-start)/12
    model.eval()
    with torch.no_grad():
        eargs=(args[0],args[1],args[2],args[6]);start=time.monotonic()
        for _ in range(12):hq,gq=model.peak_encoder(*eargs)
        torch.cuda.synchronize();encoder_per_view=(time.monotonic()-start)/(12*BATCH)
        hr,gr=model.peak_encoder(args[3],args[4],args[5],args[7]);start=time.monotonic()
        for _ in range(24):model.pair_from_encoded(args[0],args[1],args[2],hq,gq,args[3],args[4],args[5],hr,gr,args[6],args[7],args[8])
        torch.cuda.synchronize();pair_per_view=(time.monotonic()-start)/(24*BATCH)
    del model,args,hq,gq,hr,gr;gc.collect();torch.cuda.empty_cache()
    model=seeded('MASS_ACQUISITION');args=batch(inputs,q,r,a)
    torch.cuda.synchronize();start=time.monotonic()
    for _ in range(24):model.zero_grad(set_to_none=True);torch.nn.functional.binary_cross_entropy_with_logits(model(*args),target).backward()
    torch.cuda.synchronize();mass_step=(time.monotonic()-start)/24
    needed=len(np.unique(np.concatenate((bank['view_q'],bank['view_r']))))
    remaining=2*STEPS*full_step+STEPS*mass_step+2*needed*encoder_per_view+2*len(bank['view_q'])*pair_per_view+len(bank['view_q'])*mass_step/BATCH
    estimate=remaining*1.75+60
    del model,args;gc.collect();torch.cuda.empty_cache()
    return {'training_steps_per_arm':STEPS,'full_step_seconds':full_step,'mass_step_seconds':mass_step,'encoder_seconds_per_view':encoder_per_view,
            'cached_pair_seconds_per_view':pair_per_view,'required_heldout_views':needed,'remaining_wall_projection_safety1p75_plus60':estimate,
            'timing_labels_used':False,'timing_views_partition':'TRAIN','pilot_parameters_retained':False,'gate_pass':time.monotonic()-CUDA0+PRIOR_GPU+estimate<GPU_CAP}
def fit(inputs,examples,arm):
    model=seeded(arm);model.train();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    labels=examples['altered_label'] if arm=='ASSOCIATION_CONTROL' else examples['label']
    positives=int(labels.sum());negatives=int((~labels).sum());assert positives and negatives
    assert positives==int(examples['label'].sum())
    positive_weight=torch.tensor(negatives/positives,device='cuda')
    rng=np.random.default_rng(SEED);last=None;start=time.monotonic();exposure=hashlib.sha256()
    for step in range(STEPS):
        guard();index=rng.integers(len(labels),size=BATCH)
        q,r,a=train_views(inputs,examples,index,rng);args=batch(inputs,q,r,a)
        for sequence in (index,q,r,a):exposure.update(np.asarray(sequence,dtype='<i8').tobytes())
        optimizer.zero_grad(set_to_none=True);logits=model(*args);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,tensor(labels[index],torch.float32),pos_weight=positive_weight)
        assert torch.isfinite(loss);loss.backward();optimizer.step();last=float(loss.detach())
        if step%100==0:save(RUN/'GPU_PROGRESS.json',{'arm':arm,'completed_steps':step+1,'planned_steps':STEPS,'wall_seconds_since_first_cuda':time.monotonic()-CUDA0,'heldout_labels_opened':False})
    torch.cuda.synchronize();torch.save(model.state_dict(),DATA/(arm+'_weights.pt'))
    return model.eval(),{'steps':STEPS,'wall_seconds':time.monotonic()-start,'last_training_loss':last,'weights_sha256':sha(DATA/(arm+'_weights.pt')),
                         'pair_view_exposure_sha256':exposure.hexdigest(),'global_positive_weight':negatives/positives}
def score(inputs,bank,model,arm):
    m=len(bank['bank_q']);needed=np.unique(np.concatenate((bank['view_q'],bank['view_r'])));mapping=np.full(len(inputs.mz),-1,np.int32);mapping[needed]=np.arange(len(needed))
    hs=gs=None
    if arm!='MASS_ACQUISITION':
        hs=np.lib.format.open_memmap(DATA/(arm+'_encoded_h.npy'),mode='w+',dtype=np.float32,shape=(len(needed),96,64))
        gs=np.lib.format.open_memmap(DATA/(arm+'_encoded_g.npy'),mode='w+',dtype=np.float32,shape=(len(needed),128))
        with torch.no_grad():
            for start in range(0,len(needed),ENCODE_BATCH):
                guard();v=needed[start:start+ENCODE_BATCH]
                h,g=model.peak_encoder(tensor(inputs.mz[v]),tensor(inputs.intensity[v]),tensor(inputs.mask[v]),tensor(inputs.precursor[v]))
                hs[start:start+len(v)]=h.cpu().numpy();gs[start:start+len(v)]=g.cpu().numpy()
        hs.flush();gs.flush()
    sums=np.zeros(m,float);counts=np.zeros(m,np.int32);ads=np.zeros((m,7),float);adc=np.zeros((m,7),np.int32)
    with torch.no_grad():
        for start in range(0,len(bank['view_q']),SCORE_BATCH):
            guard();sl=slice(start,start+SCORE_BATCH);q=bank['view_q'][sl];r=bank['view_r'][sl];a=bank['view_acquisition'][sl]
            args=batch(inputs,q,r,a)
            if arm=='MASS_ACQUISITION':out=model(*args)
            else:
                out=model.pair_from_encoded(args[0],args[1],args[2],tensor(hs[mapping[q]]),tensor(gs[mapping[q]]),
                      args[3],args[4],args[5],tensor(hs[mapping[r]]),tensor(gs[mapping[r]]),args[6],args[7],args[8])
            values=out.cpu().numpy().astype(float);assert np.isfinite(values).all()
            rows=bank['view_row'][sl];adduct=bank['view_adduct'][sl]
            np.add.at(sums,rows,values);np.add.at(counts,rows,1);np.add.at(ads,(rows,adduct),values);np.add.at(adc,(rows,adduct),1)
    assert (counts>0).all();assert np.array_equal(adc,np.load(DATA/'bank_adduct_view_counts.npy',allow_pickle=False))
    np.save(DATA/(arm+'_scores.npy'),(sums/counts).astype(np.float32),allow_pickle=False)
    np.save(DATA/(arm+'_by_adduct.npy'),np.divide(ads,adc,out=np.full_like(ads,np.nan),where=adc>0).astype(np.float32),allow_pickle=False)
    del hs,gs;gc.collect()
def main(bundle):
    global CUDA0
    controls_receipt=controls();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert not (RUN/'TRAIN_FREEZE.json').exists();pre=read(HERE/'PREFLIGHT_SUMMARY.json');pf=read(HERE/'PREFLIGHT_FREEZE.json')
    assert pre['status']=='COMPLETE_PREFLIGHT_PASS' and pre['cpu_seconds']<=510
    assert sha(HERE/'PREFLIGHT_FREEZE.json')==pre['freeze_sha256']
    assert sha(HERE/'model.py')==pf['model_sha256'] and sha(HERE/'common.py')==pf['common_sha256'] and sha(HERE/'MODEL_PROTOCOL.txt')==pf['protocol_sha256']
    for name,digest in pre['artifacts'].items():assert sha(DATA/name)==digest
    synth=read(HERE/'SYNTHETIC_CHECKS.json');assert synth['status']=='PASS' and synth['model_sha256']==sha(HERE/'model.py')
    frozen={'protocol_sha256':sha(HERE/'MODEL_PROTOCOL.txt'),'model_sha256':sha(HERE/'model.py'),'common_sha256':sha(HERE/'common.py'),
            'trainer_sha256':sha(__file__),'evaluator_sha256':sha(RUN/'evaluate.py'),'preflight_summary_sha256':sha(HERE/'PREFLIGHT_SUMMARY.json'),
            'bundle_manifest_sha256':sha(Path(bundle)/'bundle_manifest.json'),'gpu_wall_cap_seconds':GPU_CAP,'prior_gpu_wall_upper_seconds':PRIOR_GPU,'technical_amendment_sha256':sha(RUN/'TECHNICAL_AMENDMENT.json'),'pid':os.getpid(),'controls':controls_receipt,'heldout_labels_opened':False}
    save(RUN/'TRAIN_FREEZE.json',frozen);inputs=Inputs(bundle)
    with np.load(DATA/'training_examples.npz',allow_pickle=False) as z:examples={k:z[k] for k in z.files}
    bank={k:np.load(DATA/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in ('bank_q','bank_r','view_q','view_r','view_row','view_acquisition','view_adduct')}
    state={'status':'INCOMPLETE','heldout_labels_opened':False,'arms':{}};done=threading.Event();emergency_reserve=bytearray(1024**2)
    try:
        CUDA0=time.monotonic();threading.Thread(target=watch,args=(done,),daemon=True).start()
        assert torch.cuda.is_available();torch.cuda.init();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        timing=benchmark(inputs,examples,bank);state['runtime_preflight']=timing
        save(RUN/'GPU_RUNTIME_PREFLIGHT.json',timing)
        if not timing['gate_pass']:state['status']='BUDGET_INFEASIBLE_BEFORE_FIT'
        else:
            for arm in ('FULL','MASS_ACQUISITION','ASSOCIATION_CONTROL'):
                model,receipt=fit(inputs,examples,arm);score(inputs,bank,model,arm);state['arms'][arm]=receipt
                del model;gc.collect();torch.cuda.empty_cache()
            assert len({r['pair_view_exposure_sha256'] for r in state['arms'].values()})==1
            scores={name:sha(DATA/name) for arm in ('FULL','MASS_ACQUISITION','ASSOCIATION_CONTROL','COSINE_1TO1') for name in (arm+'_scores.npy',arm+'_by_adduct.npy')}
            save(RUN/'SCORES_FREEZE.json',{'files':scores,'train_freeze_sha256':sha(RUN/'TRAIN_FREEZE.json'),'heldout_labels_opened':False,'bank_q_sha256':sha(DATA/'bank_q.npy'),'bank_r_sha256':sha(DATA/'bank_r.npy')})
            state['status']='COMPLETE_ALL_ARMS_AND_SCORES'
    except BaseException as exc:
        state['error_type']=type(exc).__name__;state['error_frames']=[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(exc.__traceback__)]
    finally:
        del emergency_reserve;gc.collect()
        state.update(cpu_seconds=time.process_time()-CPU0,total_wall_seconds=time.monotonic()-WALL0,gpu_wall_seconds=PRIOR_GPU+(time.monotonic()-CUDA0 if CUDA0 else 0.),prior_gpu_wall_upper_seconds=PRIOR_GPU,
                     memory=limits_module().memory(),train_freeze_sha256=sha(RUN/'TRAIN_FREEZE.json'))
        save(RUN/'TRAIN_SUMMARY.json',state);done.set();print(state['status'],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',required=True);args=parser.parse_args();main(Path(args.bundle))
