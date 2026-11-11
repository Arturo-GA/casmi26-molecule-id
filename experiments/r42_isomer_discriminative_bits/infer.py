import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from learning import *
@torch.inference_mode()
def main():
    assert not (HERE/'prediction_freeze.json').exists();settings();start=time.monotonic();complete=read(HERE/'TRAINING_COMPLETE.json')
    data=Inputs();contract=Targets();p=np.load(R34/'inputs/development_pairs.npy');bounds=np.load(R34/'inputs/development_boundaries.npy');files={}
    ext=loadz(R37/'inputs/spectra.npz')
    for a in ARMS:
        cp=HERE/f'models/{a}_best.pt';assert sha(cp)==complete['selected_hashes'][a]
        n=model();c=torch.load(cp,map_location='cpu',weights_only=False);n.load_state_dict(c['model']);assert original.digest_model(n)==c['digest'];n.eval().requires_grad_(False)
        logits=np.empty((len(p),4096),np.float32)
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            _,out,_=contract.outputs(n(data.batch(p[lo:hi].reshape(-1)),decode_masked=False));logits[lo:hi]=out.reshape(hi-lo,2,-1).mean(1).cpu().numpy()
        path=HERE/f'predictions/{a}_development.npy';np.save(path,logits);files[path.name]=sha(path)
        spectral=np.empty((len(ext['query']),4096),np.float32)
        for lo in range(0,len(spectral),16):
            rows=np.arange(lo,min(lo+16,len(spectral)));o=ext['offsets'];s=[ext['spectra'][o[i]:o[i+1]] for i in rows]
            b=make_blocks(s,ext['conditions'][rows],ext['adduct'][rows],ext['instrument'][rows],device='cuda')
            _,out,_=contract.outputs(n(b,decode_masked=False));spectral[rows]=out.cpu().numpy()
        sums=np.zeros((512,4096),float);np.add.at(sums,ext['query'],spectral.astype(float));counts=np.bincount(ext['query'],minlength=512);assert (counts>0).all()
        for suffix,value in [('external_spectral',spectral),('external_query',(sums/counts[:,None]).astype(np.float32))]:
            path=HERE/f'predictions/{a}_{suffix}.npy';np.save(path,value);files[path.name]=sha(path)
        log('INFERENCE_ARM_COMPLETE',arm=a);del n;torch.cuda.empty_cache()
    result=dict(status='FROZEN_BEFORE_EVALUATION',utc=utc(),files=files,seconds=time.monotonic()-start,query_answers_read=False,checkpoint_hashes=complete['selected_hashes'])
    save(HERE/'prediction_freeze.json',result);log('INFERENCE_COMPLETE',seconds=result['seconds'])
if __name__=='__main__':main()
