"""Freeze normal and isomer-swapped predictions before evaluating new labels."""
import sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *
from train import setup,Data,BATCH
from model import Compatibility
import torch
sys.path.insert(0,str(HERE.parent/'r29_held_base_smoke/upload'))
from student_model import Presence

@torch.inference_mode()
def main():
    start=time.monotonic();setup();data=Data();result=read(HERE/'training_result.json');assert len(result['models'])==12
    part=dict(np.load(HERE/'inputs/evaluation.npz'));assert 'gold' not in part;data.parts['evaluation']=part
    mapping=read(HERE/'permuted_queries.json');arrays={};pins={};audited=0
    for rec in result['models']:
        path=HERE/rec['path'];assert sha(path)==rec['sha256'];pins[str(path)]=rec['sha256']
        ck=torch.load(path,map_location='cpu',weights_only=True);model=Compatibility('graph' if rec['kind']=='graph_aug' else rec['kind']).cuda();model.load_state_dict(ck['state_dict']);model.eval()
        values=[];swapped=[]
        for lo in range(0,len(part['query']),BATCH):
            indices=np.arange(lo,min(lo+BATCH,len(part['query'])));b=data.batch('evaluation',indices);score=model(b)[0]
            if lo==0:
                cpu=copy.deepcopy(model).cpu();small={k:v[:2].cpu() for k,v in b.items()};expected=cpu(small)[0]
                torch.testing.assert_close(score[:2].cpu(),expected,rtol=2e-4,atol=5e-5);audited+=int(b['valid'][:2].sum());del cpu
            values.append(score.cpu().numpy())
            data.parts['evaluation']=dict(part,query=np.array([mapping[str(int(q))] for q in part['query']]))
            swapped.append(model(data.batch('evaluation',indices))[0].cpu().numpy());data.parts['evaluation']=part
        name=f"{rec['kind']}_{rec['seed']}";arrays[name]=np.concatenate(values);arrays[name+'_swapped']=np.concatenate(swapped)
        del model;torch.cuda.empty_cache()
    reference=read(HERE/'reference_manifest.json');assert sha(HERE/'inputs/r28_reference.npz')==reference['file_sha256']
    z=np.load(HERE/'inputs/r28_reference.npz');member=np.repeat(np.arange(len(z['pairs'])),np.diff(z['offsets']));mol=np.unpackbits(z['mol'],axis=1);frag=np.unpackbits(z['frag'],axis=1)
    for rec in reference['models']:
        path=R28/rec['path'];assert sha(path)==rec['sha256'];pins[str(path)]=rec['sha256'];ck=torch.load(path,map_location='cpu',weights_only=True)
        model=Presence(ck['input_dim'],'full').cuda();model.load_state_dict(ck['state_dict']);model.eval();num=np.zeros((len(z['pairs']),3));den=np.zeros_like(num)
        for e in range(3):
            for lo in range(0,len(frag),8192):
                hi=min(lo+8192,len(frag));one=np.eye(3,dtype=np.float32)[np.full(hi-lo,e)]
                features=np.concatenate([mol[member[lo:hi]],frag[lo:hi],(z['desc'][lo:hi,None,:]*one[:,:,None]).reshape(hi-lo,-1),one],axis=1)
                p=torch.sigmoid(model(torch.tensor(features,device='cuda'))-np.log(ck['pos_weight'])).cpu().numpy().astype(float)
                num[:,e]+=np.bincount(member[lo:hi],weights=p*z['weights'][lo:hi,e],minlength=len(z['pairs']));den[:,e]+=np.bincount(member[lo:hi],weights=p*p,minlength=len(z['pairs']))
        score=np.mean(num/np.sqrt(den),axis=1);a=np.full(part['candidates'].shape,-1e4,dtype=np.float32);a[z['pairs'][:,0],z['pairs'][:,1]]=score;arrays[f"r28_{rec['seed']}"]=a
        del model;torch.cuda.empty_cache()
    for kind in ['linear','descriptors','graph','graph_aug']:
        for suffix in ['', '_swapped']:arrays[kind+'_ensemble'+suffix]=np.mean([arrays[f'{kind}_{s}{suffix}'] for s in [31011,31012,31013]],axis=0)
    arrays['r28_ensemble']=np.mean([arrays[f'r28_{s}'] for s in [27011,27012,27013]],axis=0)
    for a in arrays.values():assert np.isfinite(a).all()
    np.savez_compressed(HERE/'results/predictions.npz',**arrays)
    report=dict(status='PREDICTIONS_FROZEN_BEFORE_EVALUATION',utc=utc(),seconds=time.monotonic()-start,models=len(result['models']),r28_models=3,
        cpu_gpu_scores=audited,pins=pins,predictions_sha256=sha(HERE/'results/predictions.npz'),evaluation_inputs_sha256=sha(HERE/'inputs/evaluation.npz'),
        training_result_sha256=sha(HERE/'training_result.json'),code_sha256=sha(Path(__file__)),model_code_sha256=sha(HERE/'model.py'),
        prepared_manifest_sha256=sha(HERE/'prepared_manifest.json'),evaluation_labels_read=False,confirmation_reserved_read=False)
    save(HERE/'prediction_freeze.json',report);print(json.dumps({k:v for k,v in report.items() if k!='pins'},indent=2),flush=True)

if __name__=='__main__':main()
