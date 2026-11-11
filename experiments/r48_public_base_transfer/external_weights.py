"""Frozen query-only gating weights; no external target/candidate answers read."""
import sys,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r48_common import *
sys.path.insert(0,str(R42))
from learning import settings,model,Targets,torch
from foundation_model import make_blocks
sys.path.insert(0,str(R46))
from selector_model import Selector,ARMS,SEEDS
os.environ['CUDA_CACHE_PATH']=str(HERE/'cache/cuda')

@torch.inference_mode()
def main():
    assert not (HERE/'EXTERNAL_WEIGHTS_READY.json').exists();disk();settings();start=time.monotonic();state('EXTRACTING_EXTERNAL_WEIGHTS',active_process=True,pid=os.getpid())
    review=read(R47/'COMPLETED_REVIEW.json');assert review['scientific_status']=='FROZEN_MULTIVIEW_PASSES_OUTER_DEVELOPMENT'
    assert sha(R47/'RESULTS.json')==review['result_sha256']
    a=loadz(R37/'inputs/spectra.npz');ids=read(R37/'inputs/query_ids.json');sids=read(R37/'inputs/spectrum_ids.json');assert len(ids)==512 and len(sids)==875
    selection=read(R46/'SELECTION_FREEZE.json')
    paths=[Path(__file__),HERE/'r48_common.py',HERE/'PHASE1_PLAN.txt',R37/'inputs/spectra.npz',R37/'inputs/query_ids.json',R37/'inputs/spectrum_ids.json',R37/'predictions/pretrained_spectral_logits.npy',
        R34/'models/pretrained_best_internal.pt',R34/'config.json',R34/'runtime.py',R34/'inputs/target_statistics.json',R42/'learning.py',R42/'r42_common.py',R42/'prepared.json',R32/'foundation_model.py',R46/'selector_model.py',R46/'common.py',R46/'SELECTION_FREEZE.json',R47/'COMPLETED_REVIEW.json']
    for r in selection['arms'].values():
        for entry in r['models'].values():
            p=ROOT/entry['path'];assert sha(p)==entry['sha256'];paths.append(p)
    save(HERE/'EXTERNAL_WEIGHT_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in paths},query_truth_read=False))
    net=model().eval().requires_grad_(False);contract=Targets();features=np.empty((len(sids),346),np.float32);logits=np.empty((len(sids),4096),np.float32)
    for lo in range(0,len(sids),16):
        hi=min(lo+16,len(sids));rows=np.arange(lo,hi)
        batch=make_blocks([a['spectra'][a['offsets'][i]:a['offsets'][i+1]] for i in rows],a['conditions'][rows],a['adduct'][rows],a['instrument'][rows],device='cuda')
        out=net(batch,decode_masked=False);_,z,_=contract.outputs(out);z=z.cpu().numpy();p=1/(1+np.exp(-np.clip(z,-60,60)))
        entropy=(p*np.logaddexp(0,-z)+(1-p)*np.logaddexp(0,z)).mean(1)
        metadata=np.column_stack([a['conditions'][rows],np.eye(11,dtype=np.float32)[a['adduct'][rows]],np.eye(5,dtype=np.float32)[a['instrument'][rows]]])
        quality=np.column_stack([entropy,p.sum(1)/128,abs(z).mean(1)/10,(z>0).mean(1)])
        features[rows]=np.column_stack([out['representation'].cpu().numpy(),metadata,quality]);logits[rows]=z
    old=np.load(R37/'predictions/pretrained_spectral_logits.npy',mmap_mode='r');err=float(abs(logits-old).max());assert err<.002
    np.save(HERE/'cache/external_features.npy',features);np.save(HERE/'cache/external_logits.npy',logits);del net
    groups=[np.flatnonzero(a['query']==q) for q in range(len(ids))];counts=np.array([len(g) for g in groups]);uniform=1/counts[a['query']]
    weights={'uniform':uniform};all_replays={}
    for arm in ARMS:
        values=[]
        for seed in SEEDS:
            entry=selection['arms'][arm]['models'][str(seed)];net=Selector(arm).cuda();net.load_state_dict(torch.load(ROOT/entry['path'],map_location='cpu',weights_only=False)['model']);net.eval()
            w=uniform.copy();maxerr=0.
            for qi,rows in enumerate(groups):
                if len(rows)>6:continue
                x=torch.tensor(features[rows][None],device='cuda');valid=torch.ones((1,len(rows)),device='cuda',dtype=torch.bool)
                out=net(x,valid)[0].cpu().numpy().astype(float);out/=out.sum();w[rows]=out
                if qi<16:
                    reverse=torch.arange(len(rows)-1,-1,-1,device='cuda');reordered=net(x[:,reverse],valid)[0].cpu().numpy();maxerr=max(maxerr,float(abs(reordered-out[::-1]).max()))
            assert maxerr<2e-6;all_replays[f'{arm}_{seed}']=maxerr;weights[f'{arm}_{seed}']=w;values.append(w);del net
        weights[arm]=np.mean(values,axis=0)
    for k in range(5):
        rng=np.random.default_rng(48000+k);w=weights['context'].copy()
        for rows in groups:w[rows]=w[rows[rng.permutation(len(rows))]]
        weights[f'shuffle_{k}']=w
    for name,w in weights.items():
        assert np.isfinite(w).all() and (w>=0).all();np.testing.assert_allclose(np.bincount(a['query'],weights=w,minlength=len(ids)),1,atol=1e-7,rtol=0)
        for rows in groups:
            if len(rows)>6:np.testing.assert_array_equal(w[rows],uniform[rows])
    np.savez_compressed(HERE/'cache/external_weights.npz',**weights,query=a['query'],spectrum_ids=np.array(sids,dtype=str),query_ids=np.array(ids,dtype=str))
    report=dict(utc=utc(),status='QUERY_ONLY_WEIGHTS_READY_NOT_PUBLIC_EVALUATION',seconds=time.monotonic()-start,queries=len(ids),spectra=len(sids),
        views_histogram={str(k):int((counts==k).sum()) for k in np.unique(counts)},uniform_fallback_gt6=int((counts>6).sum()),R37_logit_replay_max_error=err,
        permutation_replay_errors=all_replays,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,cpu_threads=torch.get_num_threads(),
        files={name:sha(HERE/'cache'/name) for name in ('external_features.npy','external_logits.npy','external_weights.npz')},
        query_truth_read=False,public_model_scored=False,sealed_read=False)
    save(HERE/'EXTERNAL_WEIGHTS_READY.json',report);state('EXTERNAL_WEIGHTS_READY_AWAIT_PUBLIC_ASSETS',active_process=False,pid=None);log('EXTERNAL_WEIGHTS_READY',**report)

if __name__=='__main__':
    try:main()
    except BaseException as ex:
        state('WEIGHT_EXTRACTION_ERROR_NO_RETRY',active_process=False,pid=None,error=repr(ex),traceback=traceback.format_exc());raise
