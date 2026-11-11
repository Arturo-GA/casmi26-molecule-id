"""Freeze fold-1 component predictions from all nine contrastively trained models."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import torch
from train import Data,setup,Presence

@torch.inference_mode()
def main():
    begin=time.monotonic();setup();data=Data();trained=read(HERE/'training_result.json');assert len(trained['models'])==9
    freeze=read(HERE/'training_freeze.json')
    for name,digest in freeze['code'].items():assert sha(HERE/name)==digest
    assert freeze['model_code_sha256']==sha(R27/'model.py')
    old=read(R27/'development_prediction_freeze.json');ions=np.load(R27/'results/development_ion_ids.npy')
    assert sha(R27/'results/development_ion_ids.npy')==old['files']['results/development_ion_ids.npy']
    files={};models=[]
    for record in trained['models']:
        path=HERE/record['path'];assert sha(path)==record['sha256'];ck=torch.load(path,map_location='cpu',weights_only=True)
        model=Presence(data.input_dim,record['kind']).cuda();model.load_state_dict(ck['state_dict']);model.eval();pred=np.empty((len(ions),3),np.float32)
        for energy in range(3):
            for start in range(0,len(ions),8192):
                ix=torch.tensor(ions[start:start+8192],device='cuda');ee=torch.full_like(ix,energy)
                pred[start:start+len(ix),energy]=torch.sigmoid(model(data.features(ix,ee))-np.log(ck['pos_weight'])).cpu().numpy()
        assert np.isfinite(pred).all() and pred.min()>=0 and pred.max()<=1
        name=f"{record['kind']}_{record['seed']}";path=HERE/f'results/predictions_{name}.npz';np.savez_compressed(path,p=pred);files[str(path.relative_to(HERE))]=sha(path)
        models.append(dict(name=name,kind=record['kind'],seed=record['seed'],checkpoint_sha256=record['sha256'],predictions=str(path.relative_to(HERE))))
        print(json.dumps(dict(completed=name,seconds=round(time.monotonic()-begin,1))),flush=True)
    save(HERE/'development_prediction_freeze.json',dict(utc=utc(),seconds=time.monotonic()-begin,code_sha256=sha(Path(__file__)),models=models,files=files,
        training_result_sha256=sha(HERE/'training_result.json'),prepared_manifest_sha256=sha(HERE/'prepared_manifest.json'),
        source_prepared_manifest_sha256=sha(R27/'prepared_manifest.json'),source_prediction_freeze_sha256=sha(R27/'development_prediction_freeze.json'),
        outcomes_scored=False,confirmation_query_read=False,panel_sha256=sha(R27/'inputs/development.json')))

if __name__=='__main__':main()
