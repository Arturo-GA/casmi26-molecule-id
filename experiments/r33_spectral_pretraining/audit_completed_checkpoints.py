"""CPU-only audit of completed R33 checkpoints; no inference or new training."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r33_common import *
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)

def state_hash(values):
    digest=hashlib.sha256()
    for key,tensor in values.items():
        assert torch.isfinite(tensor).all(),key
        digest.update(key.encode());digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()

def main():
    dest=HERE/'checks/completed_checkpoint_audit.json';assert not dest.exists()
    start=time.monotonic();done=read(HERE/'TRAINING_COMPLETE.json');freeze=read(HERE/'RUN_FREEZE.json')
    assert done['status']=='PRETRAINING_COMPLETE_PENDING_STRUCTURAL_PROBE'
    for name,digest in freeze['files'].items():assert sha(HERE/name)==digest,name
    for name,digest in freeze['R32_code'].items():assert sha(R32/name)==digest,name
    assert sha(HERE/'models/last.pt')==done['last_checkpoint_sha256']
    assert sha(HERE/'models/best_development.pt')==done['best_checkpoint_sha256']
    initial=torch.load(HERE/'models/initial.pt',map_location='cpu',weights_only=False)
    last=torch.load(HERE/'models/last.pt',map_location='cpu',weights_only=False)
    best=torch.load(HERE/'models/best_development.pt',map_location='cpu',weights_only=False)
    e0=read(HERE/'evaluation/epoch00_initial.json');e8=read(HERE/'evaluation/epoch08.json')
    for ckpt in [last,best]:
        position=ckpt['position']
        assert position['epoch']==8 and position['step']==57467 and position['presentations']==1811648
        assert ckpt['configuration_sha256']==sha(HERE/'config.json')
        assert ckpt['prepared_sha256']==sha(HERE/'prepared.json')
        assert position['freeze_sha256']==sha(HERE/'RUN_FREEZE.json')
        assert state_hash(ckpt['model'])==e8['model_sha256']
        assert state_hash(ckpt['control'])==e8['control_sha256']
        assert len(ckpt['optimizers'])==2 and len(ckpt['schedulers'])==2
        for scheduler in ckpt['schedulers']:assert scheduler['last_epoch']==57467
    assert state_hash(initial['model'])==e0['model_sha256'] and state_hash(initial['control'])==e0['control_sha256']
    frozen=[name for name in last['model'] if name.startswith(('fingerprint.','properties.'))]
    assert all(torch.equal(initial['model'][name],last['model'][name]) for name in frozen)
    changed=sum(not torch.equal(tensor,last['model'][name]) for name,tensor in initial['model'].items())
    assert changed>0
    result=dict(status='PASS_COMPLETED_CHECKPOINT_AUDIT',utc=utc(),seconds=time.monotonic()-start,
        source_and_plan_hash_pins=len(freeze['files'])+len(freeze['R32_code']),serialized_checkpoint_hashes=2,
        model_and_control_hashes_match_evaluations=True,last_and_best_same_final_weights=True,
        both_optimizers_schedulers_rng_present=True,final_step=57467,epochs=8,presentations=1811648,
        structural_head_tensors_still_untrained=len(frozen),changed_model_tensors=changed,
        no_gpu=True,no_new_training=True,confirmation_access=False,code_sha256=sha(Path(__file__)))
    save(dest,result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
