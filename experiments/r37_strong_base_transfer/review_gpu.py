"""Replay external inference and in-domain R34 sentinels; no model updates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import numpy as np,torch
from infer import model,batch,settings
sys.path.insert(0,str(R32))
from training_io import TrainingData

def correct_independent(out,stats):
    raw=out['fingerprint_logits'].detach().cpu().numpy()
    frequency=np.asarray(stats['fp_frequency'],np.float32);weight=np.asarray(stats['positive_weight'],np.float32)
    prior=np.log(frequency/(1-frequency))
    return np.where(np.asarray(stats['fp_active']),raw,prior+np.log(weight))-np.log(weight)

@torch.inference_mode()
def main():
    assert not (HERE/'checks/gpu_replay.json').exists();settings();start=time.monotonic()
    data=load_npz(HERE/'inputs/spectra.npz');stats=read(R34/'inputs/target_statistics.json')
    rows=np.random.default_rng(370371).choice(len(data['query']),12,replace=False)
    original=TrainingData(R32/'data');pairs=np.load(R34/'inputs/development_pairs.npy')
    chosen=np.random.default_rng(370372).choice(len(pairs),6,replace=False);reports={}
    for arm in ('pretrained','scratch','acquisition'):
        net=model(arm).cuda();stored=np.load(HERE/f'predictions/{arm}_spectral_logits.npy',mmap_mode='r')
        queried=[]
        for row in rows:
            value=correct_independent(net(batch(data,np.array([row]),'cuda')),stats)[0]
            np.testing.assert_allclose(value,stored[row],rtol=1e-4,atol=.002)
            queried.append(float(abs(value-stored[row]).max()))
        saved=np.load(R34/f'evaluation/development/best_internal_{arm}_logits.npy',mmap_mode='r');old_errors=[]
        for q in chosen:
            b,_=original.batch(pairs[q],device='cuda')
            value=correct_independent(net(b),stats).mean(0)
            np.testing.assert_allclose(value,saved[q],rtol=1e-4,atol=.002)
            old_errors.append(float(abs(value-saved[q]).max()))
        averaged=np.load(HERE/f'predictions/{arm}_query_logits.npy',mmap_mode='r')
        for q in range(512):
            value=np.asarray(stored[data['query']==q],float).mean(0).astype(np.float32)
            np.testing.assert_array_equal(value,averaged[q])
        reports[arm]=dict(external_spectra=12,max_external_error=max(queried),original_R34_queries=6,
                          max_original_error=max(old_errors),all_query_averages_match=True)
        del net
        torch.cuda.empty_cache()
    result=dict(status='PASS_EXTERNAL_AND_ORIGINAL_R34_GPU_REPLAY',utc=utc(),seconds=time.monotonic()-start,
        arms=reports,original_tolerance=dict(rtol=1e-4,atol=.002),peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
        query_answers_read=False,model_updates=0,script_sha256=sha(__file__))
    save(HERE/'checks/gpu_replay.json',result);log('GPU_REPLAY_PASS',**result)

if __name__=='__main__':main()
