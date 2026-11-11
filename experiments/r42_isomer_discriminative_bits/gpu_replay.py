import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from learning import *
@torch.inference_mode()
def main():
    settings();data=Inputs();contract=Targets();pairs=np.load(R34/'inputs/development_pairs.npy');result={}
    q=np.random.default_rng(42043).choice(len(pairs),24,replace=False);source=torch.load(R34/'models/pretrained_best_internal.pt',map_location='cpu',weights_only=False)['model']
    for a in ARMS:
        net=model();c=torch.load(HERE/f'models/{a}_best.pt',map_location='cpu',weights_only=False);net.load_state_dict(c['model']);net.eval()
        saved=np.load(HERE/f'predictions/{a}_development.npy',mmap_mode='r');pred=[]
        for i in q:
            _,out,_=contract.outputs(net(data.batch(pairs[i]),decode_masked=False));pred.append(out.mean(0).cpu().numpy())
        delta=float(abs(np.array(pred)-saved[q]).max());assert delta<.002
        changed=[k for k,v in c['model'].items() if not torch.equal(v.cpu(),source[k])]
        frozen_prefix=('retrieval.','mask_decoder.','mask_mass.','mask_residual.','mask_intensity.')
        assert not any(k.startswith(frozen_prefix) for k in changed)
        assert bool(changed)==(c['selection']['epoch']>0)
        result[a]=dict(selected_epoch=c['selection']['epoch'],max_logit_error=delta,changed_tensors=len(changed),
            encoder_changed=any(k.startswith(('local.','global_','peak_input.')) for k in changed),
            fingerprint_head_changed=any(k.startswith('fingerprint.') for k in changed),frozen_pretext_heads_unchanged=True)
        del net;torch.cuda.empty_cache()
    save(HERE/'checks/completed_gpu_replay.json',dict(status='PASS',queries_per_arm=24,arms=result,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3))
    log('GPU_REPLAY_PASS',arms=result)
if __name__=='__main__':main()
