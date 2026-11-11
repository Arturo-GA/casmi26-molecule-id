"""Post-training learning diagnostic on fixed fit sample and internal validation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *
from train import setup,Data,BATCH
from model import Compatibility
from evaluate import metrics
import torch

@torch.inference_mode()
def main():
    start=time.monotonic();setup();data=Data()
    selections={'fit_hard256':('fit',np.array(sorted(data.hard.tolist(),key=lambda i:h('fit_audit:'+str(data.parts['fit']['query'][i])))[:256])),
                'validation141':('validation',np.arange(len(data.parts['validation']['query'])))}
    outcomes={};arrays={}
    for rec in read(HERE/'training_result.json')['models']:
        assert sha(HERE/rec['path'])==rec['sha256'];ck=torch.load(HERE/rec['path'],map_location='cpu',weights_only=True)
        model=Compatibility('graph' if rec['kind']=='graph_aug' else rec['kind']).cuda();model.load_state_dict(ck['state_dict']);model.eval()
        name=f"{rec['kind']}_{rec['seed']}";outcomes[name]={}
        for label,(role,indices) in selections.items():
            scores=[];ce=0.
            for lo in range(0,len(indices),BATCH):
                ix=indices[lo:lo+BATCH];b=data.batch(role,ix);s=model(b)[0]
                ce+=float(torch.nn.functional.cross_entropy(s,b['gold'],reduction='sum'));scores.append(s.cpu().numpy())
            scores=np.concatenate(scores);arrays[name+'_'+label]=scores
            values=np.array([metrics(s,int(g),v>=0) for s,g,v in zip(scores,data.parts[role]['gold'][indices],data.parts[role]['candidates'][indices])])
            outcomes[name][label]=dict(n=len(indices),ce=ce/len(indices),mrr=float(values[:,0].mean()),top1_expected=float(values[:,1].sum()))
            if role=='validation':assert abs(outcomes[name][label]['ce']-rec['validation']['ce'])<1e-5
        del model;torch.cuda.empty_cache()
    result=dict(status='COMPLETE_FIXED_FIT_DIAGNOSTIC',utc=utc(),seconds=time.monotonic()-start,selection={k:v[1].tolist() for k,v in selections.items()},
                models=outcomes,evaluation_labels_read=False,used_for_selection=False,confirmation_reserved_read=False)
    save(HERE/'results/fitting_diagnostic.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['selection','models']},indent=2),flush=True)
    for kind in ['linear','descriptors','graph','graph_aug']:
        print(kind,json.dumps({label:dict(mrr=float(np.mean([outcomes[f'{kind}_{s}'][label]['mrr'] for s in [31011,31012,31013]])),
            top1_expected=float(np.mean([outcomes[f'{kind}_{s}'][label]['top1_expected'] for s in [31011,31012,31013]]))) for label in selections}),flush=True)

if __name__=='__main__':main()
