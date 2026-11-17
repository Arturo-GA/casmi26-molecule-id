"""Three fresh, equal-step local GPU fits; never accepts development labels.

Required manifest: train_features/train_targets/dev_features paths with hashes,
steps, batch_groups, seed, and prior_gpu_wall_seconds. The relation-effectivity
gate is computed and frozen here before fitting. File paths resolve under this
experiment; all outputs are new and protected from overwrite.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import time
WALL0=time.monotonic();CPU0=time.process_time()
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from model import FragmentComplementJudge,ARMS,synthetic_checks

HERE=Path(__file__).resolve().parent
PRIOR_GPU_WALL_SECONDS=26.188
EFFECTIVITY_TOLERANCE=1e-7

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)

def child(path):
    p=(HERE/path).resolve()
    if not p.is_relative_to(HERE.resolve()):raise ValueError('Experiment input escapes workspace')
    return p

def checked_arrays(path):
    with np.load(path,allow_pickle=False) as z:
        required={'X','mask','perm'}
        if not required.issubset(z.files):raise ValueError('Feature bundle requires X/mask/perm')
        x=z['X'];mask=z['mask'].astype(bool);perm=z['perm']
        row_id=z['row_id'] if 'row_id' in z.files else np.arange(len(x),dtype=np.int64)
        query_id=z['query_id'] if 'query_id' in z.files else None
        family_id=z['family_id'] if 'family_id' in z.files else None
    assert x.ndim==3 and x.shape[1]<=64 and x.shape[2]==76 and x.dtype.kind=='f'
    assert mask.shape==x.shape[:2] and perm.shape==mask.shape and perm.dtype.kind in 'iu'
    assert len(row_id)==len(x) and np.isfinite(x).all()
    assert int(perm.min())>=0 and int(perm.max())<x.shape[1]
    # Every frozen permutation is a bijection and maps valid slots to valid slots.
    assert (np.sort(perm,axis=1)==np.arange(x.shape[1])[None,:]).all()
    assert np.array_equal(np.take_along_axis(mask,perm,axis=1),mask)
    for identifiers in (query_id,family_id):
        if identifiers is not None:assert identifiers.shape==(len(x),) and identifiers.dtype.kind in 'iu'
    return dict(X=x,mask=mask,perm=perm.astype(np.int64),row_id=row_id,query_id=query_id,family_id=family_id)

def training_groups(path,n):
    with np.load(path,allow_pickle=False) as z:
        y=z['y'].astype(bool);group=z['group'];identity=z['identity'] if 'identity' in z.files else group
    assert y.shape==group.shape==identity.shape==(n,) and group.dtype.kind in 'iu'
    result=[];ids=[]
    for g in np.unique(group):
        index=np.flatnonzero(group==g)
        assert len(index)==5 and y[index].sum()==1 and len(np.unique(identity[index]))==1
        result.append((index,int(np.flatnonzero(y[index])[0])));ids.append(identity[index[0]])
    # In case a molecule contributes several grouped views, weight identities equally.
    unique,counts=np.unique(np.asarray(ids),return_counts=True)
    multiplicity={v:int(n) for v,n in zip(unique,counts)}
    weights=np.asarray([1./multiplicity[v] for v in ids],dtype=np.float32)
    assert len(unique)>=300,'At least300 fitting identities with frozen rivals required'
    return result,weights

def tensor_batch(bundle,indices,device):
    return (torch.as_tensor(bundle['X'][indices],dtype=torch.float32,device=device),
            torch.as_tensor(bundle['mask'][indices],dtype=torch.bool,device=device),
            torch.as_tensor(bundle['perm'][indices],dtype=torch.long,device=device))

def guard():
    if time.monotonic()-WALL0+PRIOR_GPU_WALL_SECONDS>=1790:raise TimeoutError('Total30min pilot wall budget approached')
    if torch.cuda.max_memory_allocated()>8*1024**3:raise MemoryError('Pilot GPU8GiB target exceeded')

def predict(model,bundle,arm,device,no_spectrum=False):
    output=np.zeros(len(bundle['X']),dtype=np.float32)
    with torch.inference_mode():
        for start in range(0,len(output),256):
            guard();index=np.arange(start,min(start+256,len(output)))
            x,m,p=tensor_batch(bundle,index,device)
            if no_spectrum:
                x=x.clone();x[...,64:74]=0
            output[index]=model(x,m,arm,p).cpu().numpy()
    assert np.isfinite(output).all()
    return output

def relation_effectivity(model,bundle,device):
    """No prediction head or development labels: compare the 32-D relation."""
    delta=np.zeros(len(bundle['X']),dtype=np.float32)
    with torch.inference_mode():
        for start in range(0,len(delta),256):
            guard();index=np.arange(start,min(start+256,len(delta)))
            x,m,p=tensor_batch(bundle,index,device)
            full=model.representation(x,m,'FULL')
            null=model.representation(x,m,'PERM',p)
            assert torch.equal(full[:,:128],null[:,:128])
            delta[index]=(full[:,128:]-null[:,128:]).abs().amax(1).cpu().numpy()
    effective=delta>EFFECTIVITY_TOLERANCE
    result={'rows_effective':int(effective.sum()),'rows':len(delta),'tolerance':EFFECTIVITY_TOLERANCE,
            'maximum_relation_change':float(delta.max(initial=0.))}
    for key in ('query_id','family_id'):
        if bundle[key] is not None:
            result[key+'_effective']=int(len(np.unique(bundle[key][effective])))
            result[key+'_total']=int(len(np.unique(bundle[key])))
    return effective,delta,result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True);args=parser.parse_args()
    path=child(args.manifest);manifest=json.loads(path.read_text(encoding='utf-8'))
    assert torch.cuda.is_available(),'This pilot requires the authorized local CUDA device'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device('cuda');torch.cuda.reset_peak_memory_stats()
    assert '5070 Ti' in torch.cuda.get_device_name(0),'Unexpected device; do not run on unapproved cloud GPU'
    assert manifest['seed']==20261117 and manifest['steps']==512 and manifest['batch_groups']==32
    assert float(manifest['prior_gpu_wall_seconds'])==PRIOR_GPU_WALL_SECONDS
    inputs={}
    for role in ('train_features','train_targets','dev_features'):
        r=manifest[role];p=child(r['path']);assert sha(p)==r['sha256'];inputs[role]=p
    out=HERE/'data/trainer';assert not out.exists(),'Preserve previous scientific attempt';out.mkdir(parents=True)
    freeze={'manifest_sha256':sha(path),'inputs':{r:sha(p) for r,p in inputs.items()},
            'model_sha256':sha(HERE/'model.py'),'trainer_sha256':sha(__file__),
            'before_fit':True,'development_labels_read':False,'synthetic_checks':synthetic_checks(),
            'torch':torch.__version__,'device':torch.cuda.get_device_name(0),'arms':list(ARMS),
            'steps_per_arm':manifest['steps'],'batch_groups':manifest['batch_groups'],'seed':manifest['seed'],
            'prior_gpu_wall_seconds':PRIOR_GPU_WALL_SECONDS,'optimizer':{'lr':1e-3,'weight_decay':1e-4}}
    save(out/'FREEZE.json',freeze)
    train=checked_arrays(inputs['train_features']);dev=checked_arrays(inputs['dev_features'])
    groups,weights=training_groups(inputs['train_targets'],len(train['X']))
    assert dev['query_id'] is not None and dev['family_id'] is not None
    scores={};receipts={};initial_hashes=[]
    try:
        torch.manual_seed(manifest['seed']);torch.cuda.manual_seed_all(manifest['seed'])
        prefit=FragmentComplementJudge().to(device).eval()
        effective,delta,prefit_report=relation_effectivity(prefit,dev,device)
        _,_,train_effectivity=relation_effectivity(prefit,train,device)
        np.savez_compressed(out/'PREFIT_EFFECTIVITY.npz',effective=effective,delta=delta,
                            row_id=dev['row_id'],query_id=dev['query_id'],family_id=dev['family_id'])
        passed=prefit_report['query_id_effective']>=50 and prefit_report['family_id_effective']>=20
        save(out/'PREFIT_GATE.json',{'status':'PASS_EFFECTIVE_BEFORE_FIT' if passed else 'CONTROL_INSUFFICIENT_NO_FIT',
                                   'development':prefit_report,'training':train_effectivity,
                                   'mask_sha256':sha(out/'PREFIT_EFFECTIVITY.npz'),'no_prediction_head_used':True})
        del prefit;torch.cuda.empty_cache()
        if not passed:
            save(out/'SUMMARY.json',{'status':'CONTROL_INSUFFICIENT_NO_FIT','prefit_gate':prefit_report,
                                    'development_labels_read':False,'wall_seconds':time.monotonic()-WALL0,
                                    'cpu_seconds':time.process_time()-CPU0,'cloud_usd':0})
            return
        for arm in ARMS:
            guard();torch.manual_seed(manifest['seed']);torch.cuda.manual_seed_all(manifest['seed'])
            model=FragmentComplementJudge().to(device)
            initial=hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in model.state_dict().values())).hexdigest()
            initial_hashes.append(initial);assert len(set(initial_hashes))==1
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
            rng=np.random.default_rng(manifest['seed']);loss_trace=[];arm_start=time.monotonic()
            model.train()
            for step in range(manifest['steps']):
                guard();chosen=rng.integers(len(groups),size=manifest['batch_groups'])
                rows=np.concatenate([groups[g][0] for g in chosen])
                x,m,p=tensor_batch(train,rows,device);logits=model(x,m,arm,p)
                losses=[];cursor=0
                for g in chosen:
                    length=len(groups[g][0]);positive=groups[g][1];part=logits[cursor:cursor+length]
                    losses.append((torch.logsumexp(part,dim=0)-part[positive])*float(weights[g]));cursor+=length
                loss=torch.stack(losses).sum()/float(weights[chosen].sum())
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
                if step==0 or (step+1)%100==0:
                    loss_trace.append({'step':step+1,'loss':float(loss.detach())})
                    save(out/'PROGRESS.json',{'arm':arm,'step':step+1,'steps':manifest['steps'],
                                            'wall_seconds':time.monotonic()-WALL0})
            model.eval()
            if arm=='FULL':
                _,_,postfit_report=relation_effectivity(model,dev,device)
                save(out/'POSTFIT_EFFECTIVITY_DIAGNOSTIC.json',{'development':postfit_report,
                     'does_not_change_gate_or_prefit_mask':True,'prediction_head_used':False})
            scores[arm]=predict(model,dev,arm,device)
            if arm=='FULL':
                scores['FULL_NO_SPECTRUM']=predict(model,dev,arm,device,no_spectrum=True)
                np.savez_compressed(out/'FULL_NO_SPECTRUM_scores.npz',score=scores['FULL_NO_SPECTRUM'],
                                    row_id=dev['row_id'],valid=dev['mask'].any(1))
            modelpath=out/f'{arm}.pt';torch.save({'state_dict':model.state_dict(),'arm':arm,'manifest_sha256':freeze['manifest_sha256']},modelpath)
            receipts[arm]={'steps':manifest['steps'],'initial_state_sha256':initial,'model_sha256':sha(modelpath),
                           'parameters':sum(p.numel() for p in model.parameters()),'loss_trace':loss_trace,
                           'wall_seconds':time.monotonic()-arm_start}
            np.savez_compressed(out/f'{arm}_scores.npz',score=scores[arm],row_id=dev['row_id'],valid=dev['mask'].any(1))
            del model,optimizer;torch.cuda.empty_cache()
        # All three predictions exist before any evaluator sees development labels.
        for role,p in inputs.items():assert sha(p)==freeze['inputs'][role]
        assert sha(HERE/'model.py')==freeze['model_sha256'] and sha(__file__)==freeze['trainer_sha256']
        result={'status':'COMPLETE_THREE_ARMS_SCORES_FROZEN_NO_DEV_LABELS','arms':receipts,
                'predictions':{arm:sha(out/f'{arm}_scores.npz') for arm in scores},'freeze_sha256':sha(out/'FREEZE.json'),
                'no_spectrum_diagnostic':{'same_weights_as':'FULL','zero_feature_slice':[64,74],
                                          'fourth_fit':False,'interpretation':'Out-of-distribution inference ablation'},
                'development_rows':len(dev['X']),'train_groups':len(groups),'development_labels_read':False,
                'wall_seconds':time.monotonic()-WALL0,'cpu_seconds':time.process_time()-CPU0,
                'prior_gpu_wall_seconds':PRIOR_GPU_WALL_SECONDS,
                'total_pilot_wall_seconds':time.monotonic()-WALL0+PRIOR_GPU_WALL_SECONDS,
                'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'cloud_usd':0}
        save(out/'SUMMARY.json',result);print(json.dumps(result),flush=True)
    except Exception as error:
        save(out/'STOPPED.json',{'status':'TECH_INCOMPLETE_PRESERVE_ATTEMPT','error_type':type(error).__name__,
                                'finished_arms':list(receipts),'wall_seconds':time.monotonic()-WALL0,
                                'development_labels_read':False})
        raise

if __name__=='__main__':main()
