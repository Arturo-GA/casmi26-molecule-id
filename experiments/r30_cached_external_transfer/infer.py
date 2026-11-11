"""Fixed GPU inference on cached candidates; no labels, optimization or cloud work."""
import sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *
sys.path.insert(0,str(R29/'upload'))
import torch
from student_model import Presence

@torch.inference_mode()
def main():
    begin=time.monotonic();torch.set_num_threads(1);torch.set_num_interop_threads(1);assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)
    manifest=read(HERE/'prepared_manifest.json');inputs=HERE/'inputs'
    for name,digest in manifest['files'].items():assert sha(inputs/name)==digest
    for path,digest in manifest['sources'].items():assert sha(path)==digest
    offsets=np.load(inputs/'offsets.npy');member=np.repeat(np.arange(len(offsets)-1),np.diff(offsets));n=len(offsets)-1
    packed_m=np.load(inputs/'molecule_fp.npy');packed_i=np.load(inputs/'ion_fp.npy');desc_np=np.load(inputs/'descriptors.npy')
    mfp=torch.tensor(np.unpackbits(packed_m,axis=1),device='cuda',dtype=torch.uint8);ifp=torch.tensor(np.unpackbits(packed_i,axis=1),device='cuda',dtype=torch.uint8)
    desc=torch.tensor(desc_np,device='cuda');members=torch.tensor(member,device='cuda');weights=np.load(inputs/'weights.npy');shuffled=np.load(inputs/'shuffled_weights.npy')
    arrays={};uniform=np.bincount(member,weights=weights,minlength=n)/np.sqrt(np.diff(offsets));arrays['uniform']=uniform
    audit=[];rng=np.random.default_rng(30071);chosen=rng.choice(len(member),256,replace=False)
    for rec in manifest['models']:
        assert sha(rec['path'])==rec['sha256'];ck=torch.load(rec['path'],map_location='cpu',weights_only=True)
        cpu=Presence(ck['input_dim'],ck['kind']);cpu.load_state_dict(ck['state_dict']);cpu.eval();model=copy.deepcopy(cpu).cuda();model.eval()
        numerator=np.zeros((n,3));denominator=np.zeros((n,3));control=np.zeros((n,3))
        for e in range(3):
            one=np.eye(3,dtype=np.float32)[np.full(len(chosen),e)]
            expected=np.concatenate([np.unpackbits(packed_m[member[chosen]],axis=1),np.unpackbits(packed_i[chosen],axis=1),(desc_np[chosen,None,:]*one[:,:,None]).reshape(len(chosen),-1),one],axis=1)
            torch.testing.assert_close(cpu(torch.tensor(expected)),model(torch.tensor(expected,device='cuda')).cpu(),rtol=1e-3,atol=1e-4)
            for start in range(0,len(member),8192):
                stop=min(start+8192,len(member));o=torch.zeros((stop-start,3),device='cuda');o[:,e]=1
                x=torch.cat([mfp[members[start:stop]].float(),ifp[start:stop].float(),(desc[start:stop,None,:]*o[:,:,None]).flatten(1),o],dim=1)
                p=torch.sigmoid(model(x)-np.log(ck['pos_weight'])).cpu().numpy().astype(float)
                numerator[:,e]+=np.bincount(member[start:stop],weights=p*weights[start:stop],minlength=n)
                denominator[:,e]+=np.bincount(member[start:stop],weights=p*p,minlength=n)
                if rec['name'].startswith('r28_full_'):control[:,e]+=np.bincount(member[start:stop],weights=p*shuffled[start:stop,e],minlength=n)
                assert time.monotonic()-begin<1200,'Inference budget exceeded'
        arrays[rec['name']]=np.mean(numerator/np.sqrt(denominator),axis=1)
        if rec['name'].startswith('r28_full_'):arrays[rec['name'].replace('full','shuffled')]=np.mean(control/np.sqrt(denominator),axis=1)
        assert np.isfinite(arrays[rec['name']]).all();audit.append(dict(name=rec['name'],cpu_gpu_logits=768,checkpoint_sha256=rec['sha256']))
        print(json.dumps(dict(model=rec['name'],seconds=round(time.monotonic()-begin,1),gpu_gib=round(torch.cuda.max_memory_allocated()/1024**3,3))),flush=True)
        del cpu,model;torch.cuda.empty_cache()
    for prefix in ['r28_full','r28_linear','r28_descriptors','r27_full','r28_shuffled']:arrays[prefix+'_ensemble']=np.mean([arrays[f'{prefix}_{s}'] for s in [27011,27012,27013]],axis=0)
    (HERE/'results').mkdir(exist_ok=True);np.savez_compressed(HERE/'results/predictions.npz',**arrays)
    report=dict(status='PREDICTIONS_FROZEN_BEFORE_R30_LABELS',utc=utc(),seconds=time.monotonic()-begin,models=len(audit),gpu=torch.cuda.get_device_name(0),peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
        cpu_gpu_logits=sum(v['cpu_gpu_logits'] for v in audit),audits=audit,prepared_manifest_sha256=sha(HERE/'prepared_manifest.json'),predictions_sha256=sha(HERE/'results/predictions.npz'),
        code_sha256=sha(Path(__file__)),labels_read=False,confirmation_reserved_read=False)
    save(HERE/'prediction_freeze.json',report);print(json.dumps({k:v for k,v in report.items() if k!='audits'},indent=2),flush=True)

if __name__=='__main__':main()
