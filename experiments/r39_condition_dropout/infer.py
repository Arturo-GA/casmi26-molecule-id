"""Final inference after checkpoint selection; no query answers loaded."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from learning import *

def corrected(out,stats):
    raw=out['fingerprint_logits'];w=torch.tensor(stats['positive_weight'],device=raw.device,dtype=raw.dtype)
    f=torch.tensor(stats['fp_frequency'],device=raw.device,dtype=raw.dtype);active=torch.tensor(stats['fp_active'],device=raw.device)
    return torch.where(active,raw,torch.logit(f)+w.log())-w.log()

def selected_model(a):
    p=HERE/f'models/{a}_best.pt';assert sha(p)==read(HERE/'TRAINING_COMPLETE.json')['selected_checkpoint_hashes'][a]
    n=make_model();c=torch.load(p,map_location='cpu',weights_only=False);n.load_state_dict(c['model'])
    assert digest(n)==c['model_digest'];n.eval().requires_grad_(False);return n

def external_batch(data,rows,device='cuda'):
    o=data['offsets'];spectra=[data['spectra'][o[i]:o[i+1]] for i in rows]
    return make_blocks(spectra,data['conditions'][rows],data['adduct'][rows],data['instrument'][rows],device=device)

@torch.inference_mode()
def main():
    assert not (HERE/'prediction_freeze.json').exists();torch_settings(torch);start=time.monotonic()
    data=Inputs();stats=read(R34/'inputs/target_statistics.json');pairs=np.load(R34/'inputs/development_pairs.npy');bounds=np.load(R34/'inputs/development_boundaries.npy')
    external=load_npz(R37/'inputs/spectra.npz');files={};timings={}
    for a in ARMS:
        net=selected_model(a);begin=time.monotonic();maps={}
        for m in MODES:maps[m]=np.lib.format.open_memmap(HERE/f'predictions/{a}_{m}.tmp',mode='w+',dtype=np.float32,shape=(4096,4096))
        for bi,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
            b=data.batch(pairs[lo:hi].reshape(-1))
            for code,m in enumerate(MODES):
                v=corrected(net(masked(b,np.full(hi-lo,code))),stats).reshape(hi-lo,2,-1).mean(1).cpu().numpy()
                assert np.isfinite(v).all();maps[m][lo:hi]=v
            if (bi+1)%128==0:state('FINAL_INFERENCE',active_process=True,pid=os.getpid(),arm=a,queries_done=int(hi))
        for m in MODES:maps[m].flush()
        maps.clear()
        for m in MODES:
            p=HERE/f'predictions/{a}_{m}.npy';os.replace(p.with_suffix('.tmp'),p);files[p.name]=sha(p)
        n=len(external['query']);spectral=np.empty((n,4096),np.float32);sums=np.zeros((512,4096),float)
        for lo in range(0,n,16):
            rows=np.arange(lo,min(n,lo+16));spectral[rows]=corrected(net(external_batch(external,rows)),stats).cpu().numpy()
            np.add.at(sums,external['query'][rows],spectral[rows].astype(float))
        count=np.bincount(external['query'],minlength=512);assert (count>0).all()
        averaged=(sums/count[:,None]).astype(np.float32)
        for name,value in [('external_spectral',spectral),('external_query',averaged)]:
            p=HERE/f'predictions/{a}_{name}.npy';np.save(p,value);files[p.name]=sha(p)
        timings[a]=time.monotonic()-begin;log('INFERENCE_ARM_COMPLETE',arm=a,seconds=timings[a]);del net;torch.cuda.empty_cache()
    report=dict(status='PREDICTIONS_FROZEN_BEFORE_EVALUATION',utc=utc(),seconds=time.monotonic()-start,files=files,timings=timings,
        training_complete_sha256=sha(HERE/'TRAINING_COMPLETE.json'),peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,
        development_queries=4096,external_queries=512,external_spectra=875,query_labels_read=False)
    save(HERE/'prediction_freeze.json',report);log('PREDICTIONS_FROZEN',seconds=report['seconds'])

if __name__=='__main__':main()
