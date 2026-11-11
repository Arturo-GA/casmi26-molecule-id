"""CPU-only replay of new-model predictions and all frozen R28 reference scores."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *
from model import Compatibility
import torch
sys.path.insert(0,str(HERE.parent/'r29_held_base_smoke/upload'))
from student_model import Presence

@torch.inference_mode()
def main():
    start=time.monotonic();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    frozen=read(HERE/'prediction_freeze.json');assert sha(HERE/'results/predictions.npz')==frozen['predictions_sha256']
    pred=np.load(HERE/'results/predictions.npz');part=dict(np.load(HERE/'inputs/evaluation.npz'))
    names=['spectra','spectrum_offsets','histograms','numbers','atoms','bonds','atom_mask','descriptors','fingerprints']
    arrays={k:np.load(HERE/f'inputs/{k}.npy',mmap_mode='r') for k in names}
    sample=sorted(range(len(part['query'])),key=lambda i:h('audit_cpu:'+str(part['query'][i])))[:8]
    swaps=read(HERE/'permuted_queries.json');batches={}
    for i in sample:
        cs=part['candidates'][i];valid=cs>=0;ids=np.maximum(cs,0)
        for swap in [False,True]:
            q=int(part['query'][i]);q=int(swaps[str(q)]) if swap else q;a,b=arrays['spectrum_offsets'][q:q+2]
            batch=dict(spectra=torch.tensor(np.array(arrays['spectra'][a:b]))[None],peak_mask=torch.ones((1,b-a),dtype=torch.bool),
                hist=torch.tensor(np.array(arrays['histograms'][q:q+1])),valid=torch.tensor(valid)[None])
            for name in ['numbers','atoms','bonds','atom_mask','descriptors']:batch[name]=torch.tensor(np.array(arrays[name][ids]))[None]
            batch['atom_mask']&=batch['valid'][:,:,None];batch['fingerprints']=torch.tensor(np.unpackbits(arrays['fingerprints'][ids],axis=1),dtype=torch.float32)[None]
            batches[i,swap]=batch
    worst=0.;scores=0
    for rec in read(HERE/'training_result.json')['models']:
        path=HERE/rec['path'];assert sha(path)==rec['sha256'];ck=torch.load(path,map_location='cpu',weights_only=True)
        model=Compatibility('graph' if rec['kind']=='graph_aug' else rec['kind']);model.load_state_dict(ck['state_dict']);model.eval()
        for i in sample:
            for swap in [False,True]:
                name=f"{rec['kind']}_{rec['seed']}"+('_swapped' if swap else '')
                actual=model(batches[i,swap])[0][0].numpy();expected=pred[name][i];valid=part['candidates'][i]>=0
                np.testing.assert_allclose(actual[valid],expected[valid],rtol=2e-4,atol=8e-5)
                worst=max(worst,float(abs(actual[valid]-expected[valid]).max()));scores+=int(valid.sum())
    reference=read(HERE/'reference_manifest.json');assert sha(HERE/'inputs/r28_reference.npz')==reference['file_sha256']
    z=np.load(HERE/'inputs/r28_reference.npz');member=np.repeat(np.arange(len(z['pairs'])),np.diff(z['offsets']));mol=np.unpackbits(z['mol'],axis=1);frag=np.unpackbits(z['frag'],axis=1);r28error=0.;r28count=0
    for rec in reference['models']:
        assert sha(R28/rec['path'])==rec['sha256'];ck=torch.load(R28/rec['path'],map_location='cpu',weights_only=True)
        model=Presence(ck['input_dim'],'full');model.load_state_dict(ck['state_dict']);model.eval();out=[]
        # Per-pair dot products instead of the inference routine's global accumulation.
        for i,(a,b) in enumerate(zip(z['offsets'][:-1],z['offsets'][1:])):
            energy_scores=[]
            for e in range(3):
                one=np.zeros((b-a,3),np.float32);one[:,e]=1
                features=np.concatenate([np.repeat(mol[i:i+1],b-a,axis=0),frag[a:b],(z['desc'][a:b,None,:]*one[:,:,None]).reshape(b-a,-1),one],axis=1)
                p=torch.sigmoid(model(torch.tensor(features))-np.log(ck['pos_weight'])).numpy().astype(float)
                energy_scores.append(float(np.dot(p,z['weights'][a:b,e])/np.linalg.norm(p)))
            out.append(np.mean(energy_scores))
        expected=pred[f"r28_{rec['seed']}"][z['pairs'][:,0],z['pairs'][:,1]]
        np.testing.assert_allclose(out,expected,rtol=5e-5,atol=2e-6);r28error=max(r28error,float(abs(np.array(out)-expected).max()));r28count+=len(out)
    report=dict(status='PASS_CPU_REPLAY',utc=utc(),seconds=time.monotonic()-start,queries=len(sample),new_model_scores=scores,new_model_max_error=worst,
        r28_scores=r28count,r28_max_error=r28error,gpu_used=False,confirmation_reserved_read=False)
    save(HERE/'checks/numerical_audit.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
