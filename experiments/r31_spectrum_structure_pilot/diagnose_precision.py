"""Fit-only audit of training precision and spectrum dependence; no optimization."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *
from train import setup,Data,BATCH
from model import Compatibility
import torch

@torch.inference_mode()
def main():
    start=time.monotonic();setup();data=Data();part=data.parts['fit'];selected=np.array(sorted(data.hard.tolist(),key=lambda i:h('precision:'+str(part['query'][i])))[:256])
    lookup={int(m):int(q) for m,q in zip(part['molecule'],part['query'])};swapped=part['query'].copy()
    for i in selected:
        rivals=[int(c) for c in part['candidates'][i] if c>=0 and c!=part['molecule'][i] and int(c) in lookup]
        assert rivals;swapped[i]=lookup[rivals[0]]
    outcomes=[]
    for rec in read(HERE/'training_result.json')['models']:
        assert sha(HERE/rec['path'])==rec['sha256'];ck=torch.load(HERE/rec['path'],map_location='cpu',weights_only=True)
        model=Compatibility('graph' if rec['kind']=='graph_aug' else rec['kind']).cuda();model.load_state_dict(ck['state_dict']);model.eval()
        normal=[];low=[];counter=[]
        for lo in range(0,len(selected),BATCH):
            ix=selected[lo:lo+BATCH];b=data.batch('fit',ix);normal.append(model(b)[0].cpu().numpy())
            with torch.autocast('cuda',dtype=torch.bfloat16):low.append(model(b)[0].float().cpu().numpy())
            data.parts['fit']=dict(part,query=swapped);counter.append(model(data.batch('fit',ix))[0].cpu().numpy());data.parts['fit']=part
        normal=np.concatenate(normal);low=np.concatenate(low);counter=np.concatenate(counter);mask=part['candidates'][selected]>=0
        original_margin=[];low_margin=[];counter_margin=[]
        for i,j in enumerate(selected):
            gold=int(part['gold'][j]);other=[k for k in np.flatnonzero(mask[i]) if k!=gold]
            original_margin.append(float(normal[i,gold]-max(normal[i,other])));low_margin.append(float(low[i,gold]-max(low[i,other])));counter_margin.append(float(counter[i,gold]-max(counter[i,other])))
        a=np.array(original_margin);b=np.array(low_margin);c=np.array(counter_margin)
        outcomes.append(dict(kind=rec['kind'],seed=rec['seed'],n=len(selected),fp32_exact_ties=int((a==0).sum()),bf16_exact_ties=int((b==0).sum()),
            bf16_erased_nonzero_margin=int(((a!=0)&(b==0)).sum()),median_abs_fp32_margin=float(np.median(abs(a))),
            median_abs_precision_error=float(np.median(abs(a-b))),median_abs_spectrum_swap_effect=float(np.median(abs(a-c))),
            argmax_disagreement=int((normal.argmax(1)!=low.argmax(1)).sum()),precision_error_larger_than_margin=int((abs(a-b)>abs(a)).sum())))
        del model;torch.cuda.empty_cache()
    report=dict(status='COMPLETE_FIT_ONLY_PRECISION_DIAGNOSTIC',utc=utc(),seconds=time.monotonic()-start,models=outcomes,optimization_steps=0,evaluation_labels_read=False,confirmation_reserved_read=False)
    save(HERE/'results/precision_diagnostic.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
