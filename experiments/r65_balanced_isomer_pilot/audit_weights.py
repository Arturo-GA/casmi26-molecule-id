"""CPU tensor comparison in the Torch interpreter; no GPU initialization."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commone import *
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)

assert not(E/'WEIGHT_AUDIT.json').exists()
trained=c.read(E/'TRAINING_COMPLETE.json')
for n,h in trained['files'].items():assert c.sha(E/n)==h,n
original=torch.load(c.R63/'models/mass_step2400.pt',map_location='cpu',weights_only=False)['model']
tail=torch.load(E/'models/updated_tail.pt',map_location='cpu',weights_only=False)['model']
changes={};frozen_equal={}
for prefix,source in [('layer.','global_.layers.3.'),('norm.','global_.norm.'),('fingerprint.','fingerprint.')]:
    names=[k for k in tail if k.startswith(prefix)]
    assert names
    changed=sum(not torch.equal(tail[k],original[source+k[len(prefix):]]) for k in names)
    if prefix=='layer.':changes['last_global_layer_tensors']=changed;assert changed>0
    else:frozen_equal[prefix]=changed==0;assert changed==0
base=torch.load(A/'models/global_step2400.pt',map_location='cpu',weights_only=False)['model']
for name in ARMS:
    value=torch.load(E/f'models/{name}.pt',map_location='cpu',weights_only=False)['model']
    assert set(value)==set(base)
    changes[name+'_head_tensors']=sum(not torch.equal(value[k],base[k]) for k in value)
    assert changes[name+'_head_tensors']>0
c.save(E/'WEIGHT_AUDIT.json',dict(utc=c.utc(),status='PASS_ALLOWED_PARAMETER_CHANGES',changes=changes,
       frozen_projection_and_norm_equal=frozen_equal,all_loaded_on_cpu=True,source_sha256=c.sha(Path(__file__))))
print('WEIGHT_AUDIT PASS',changes,frozen_equal,flush=True)

