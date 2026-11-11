"""Freeze predictions on the predetermined fold-1 candidates, before scoring outcomes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import torch
from train import Data,setup
from model import Presence

@torch.inference_mode()
def main():
    began=time.monotonic();setup();data=Data()
    trained=read(HERE/'training_result.json');assert len(trained['models'])==9
    frozen=read(HERE/'training_freeze.json')
    for name,digest in frozen['code'].items():assert sha(HERE/name)==digest,name
    panel=read(HERE/'inputs/development.json');index={s['key']:i for i,s in enumerate(data.structures)}
    assert len(panel)==256 and all(p['fold']==1 for p in panel)
    mids=sorted({index[k] for p in panel for k in p['candidate_keys']})
    ions=np.concatenate([np.arange(*data.offsets_np[m:m+2]) for m in mids])
    np.save(HERE/'results/development_ion_ids.npy',ions,allow_pickle=False)
    artifacts={};summaries=[]
    for record in trained['models']:
        path=HERE/record['path'];assert sha(path)==record['sha256']
        ck=torch.load(path,map_location='cpu',weights_only=True)
        model=Presence(data.input_dim,record['kind']).cuda();model.load_state_dict(ck['state_dict']);model.eval()
        pred=np.empty((len(ions),3),np.float32)
        for energy in range(3):
            for start in range(0,len(ions),8192):
                ii=torch.tensor(ions[start:start+8192],device='cuda');ee=torch.full_like(ii,energy)
                # FP32 inference: no autocast-rounding ties introduced in candidate ordering.
                logits=model(data.features(ii,ee))
                pred[start:start+len(ii),energy]=torch.sigmoid(logits-np.log(ck['pos_weight'])).cpu().numpy()
        assert np.isfinite(pred).all() and pred.min()>=0 and pred.max()<=1
        name=f"{record['kind']}_{record['seed']}";out=HERE/f'results/predictions_{name}.npz'
        np.savez_compressed(out,p=pred);artifacts[str(out.relative_to(HERE))]=sha(out)
        summaries.append(dict(name=name,kind=record['kind'],seed=record['seed'],checkpoint_sha256=record['sha256'],predictions=str(out.relative_to(HERE))))
        print(json.dumps(dict(completed=name,ions=len(ions),seconds=round(time.monotonic()-began,2))),flush=True)
    artifacts['results/development_ion_ids.npy']=sha(HERE/'results/development_ion_ids.npy')
    save(HERE/'development_prediction_freeze.json',dict(utc=utc(),seconds=time.monotonic()-began,code_sha256=sha(Path(__file__)),
        prepared_manifest_sha256=sha(HERE/'prepared_manifest.json'),training_result_sha256=sha(HERE/'training_result.json'),
        panel_sha256=sha(HERE/'inputs/development.json'),models=summaries,files=artifacts,
        query_count=len(panel),candidate_structures=len(mids),ions=len(ions),outcomes_scored=False,confirmation_query_read=False))

if __name__=='__main__':main()
