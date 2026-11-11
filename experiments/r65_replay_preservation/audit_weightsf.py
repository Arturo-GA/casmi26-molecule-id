"""CPU tensor audit; no CUDA initialization."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commonf import *
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
assert not(R/'WEIGHT_AUDIT.json').exists()
trained=c.read(R/'TRAINING_COMPLETE.json')
for n,h in trained['files'].items():assert c.sha(R/n)==h,n
original=torch.load(c.R63/'models/mass_step2400.pt',map_location='cpu',weights_only=False)['model']
base=torch.load(A/'models/global_step2400.pt',map_location='cpu',weights_only=False)['model']
changes={};fixed={}
for name in NEW_ARMS:
    tail=torch.load(R/f'models/{name}_tail.pt',map_location='cpu',weights_only=False)['model']
    for prefix,source in [('layer.','global_.layers.3.'),('norm.','global_.norm.'),('fingerprint.','fingerprint.')]:
        names=[k for k in tail if k.startswith(prefix)];assert names
        changed=sum(not torch.equal(tail[k],original[source+k[len(prefix):]]) for k in names)
        if prefix=='layer.':assert changed>0;changes[name+'_layer']=changed
        else:assert changed==0;fixed[name+'/'+prefix]=True
    head=torch.load(R/f'models/{name}.pt',map_location='cpu',weights_only=False)['model'];assert set(head)==set(base)
    changed=sum(not torch.equal(head[k],base[k]) for k in base);assert changed>0;changes[name+'_head']=changed
assert c.sha(E/'models/pair_unfrozen.pt')==c.read(E/'TRAINING_COMPLETE.json')['files']['models\\pair_unfrozen.pt']
assert c.sha(E/'models/updated_tail.pt')==c.read(E/'TRAINING_COMPLETE.json')['files']['models\\updated_tail.pt']
c.save(R/'WEIGHT_AUDIT.json',dict(status='PASS_ALLOWED_PARAMETER_CHANGES',utc=c.utc(),changes=changes,
    frozen_projection_and_norm_equal=fixed,reused_control_unchanged=True,script_sha256=c.sha(Path(__file__))))
print('WEIGHT_AUDIT PASS',changes,flush=True)
