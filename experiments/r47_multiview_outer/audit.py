import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r47_common import *
sys.path.insert(0,str(R46))
from selector_model import Selector,settings,indices,torch

def main():
    assert not (HERE/'COMPLETED_REVIEW.json').exists();settings();start=time.monotonic()
    pins=read(HERE/'INPUT_FREEZE.json')['files']
    for p,h in pins.items():assert sha(ROOT/p)==h,p
    for name,h in read(HERE/'prediction_freeze.json')['files'].items():assert sha(HERE/'predictions'/name)==h
    for p,h in read(HERE/'EVALUATION_FREEZE.json')['files'].items():assert sha(ROOT/p)==h
    s=loadz(HERE/'evaluation/scores.npz');metrics=loadz(HERE/'evaluation/metrics.npz');view=loadz(HERE/'inputs/views.npz');weights=loadz(HERE/'predictions/weights.npz')
    names=s['names'].tolist();assert np.array_equal(s['names'],metrics['names']);checked=0
    for q in range(len(view['query_indices'])):
        lo,hi=s['offsets'][q:q+2];at=s['truth'][q]
        for col in range(len(names)):
            want=np.zeros(4)
            if at>=0:
                values=s['scores'][lo:hi,col];target=values[at];before=np.count_nonzero(values>target+1e-6);ties=np.count_nonzero(abs(values-target)<=1e-6)
                want=np.mean([[1/r if r<=25 else 0,r==1,r<=3,r<=25] for r in range(before+1,before+ties+1)],axis=0)
            np.testing.assert_allclose(want,metrics['metrics'][col,q],atol=1e-12,rtol=0);checked+=1
    features=np.load(HERE/'predictions/features.npy',mmap_mode='r');selection=read(HERE/'SELECTION_COPY.json');sample=np.random.default_rng(47047).choice(len(view['query_indices']),32,replace=False)
    ix,valid=indices(view['offsets'],sample);x=torch.tensor(np.asarray(features[ix]),device='cuda');mask=torch.tensor(valid,device='cuda');replays={}
    with torch.inference_mode():
        for arm,record in selection['arms'].items():
            for seed,entry in record['models'].items():
                net=Selector(arm).cuda();net.load_state_dict(torch.load(ROOT/entry['path'],map_location='cpu',weights_only=False)['model']);net.eval()
                actual=net(x,mask).cpu().numpy();err=float(abs(actual-weights[f'{arm}_{seed}'][sample]).max());assert err<2e-6
                replays[f'{arm}_{seed}']=err;del net
    f=loadz(R36/'features/development.npz');fp=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r');logits=np.load(HERE/'predictions/spectral_logits.npy',mmap_mode='r');maxerr=0.
    for q in sample:
        lo,hi=f['offsets'][q:q+2];vl,vh=view['offsets'][q:q+2];w=weights['context'][q,:vh-vl].astype(float);w/=w.sum()
        pooled=np.asarray(logits[vl:vh],float).T@w
        raw=np.unpackbits(fp[f['rep_ids'][lo:hi]],axis=1).astype(float)@pooled-16*f['scale'][q]*f['penalties'][lo:hi,3]
        keys,inv=np.unique(f['keys'][lo:hi],return_inverse=True);score=np.full(len(keys),-np.inf);np.maximum.at(score,inv,raw)
        sl,sh=s['offsets'][q:q+2];np.testing.assert_array_equal(keys,s['keys'][sl:sh]);err=float(abs(score-s['scores'][sl:sh,names.index('context')]).max());assert err<1e-8;maxerr=max(maxerr,err)
    counts=np.diff(view['offsets'])
    for k in range(5):
        rng=np.random.default_rng(47000+k);expected=weights['context'].copy()
        for q,count in enumerate(counts):expected[q,:count]=expected[q,rng.permutation(count)]
        np.testing.assert_array_equal(expected,weights[f'shuffle_{k}'])
    result=read(HERE/'RESULTS.json');report=dict(utc=utc(),status='AUDIT_PASSED',scientific_status=result['status'],pinned_files_verified=len(pins),rankings_reconstructed=checked,
        candidate_score_groups_replayed=32,max_score_error=maxerr,model_replay_errors=replays,seconds=time.monotonic()-start,no_fitting=True,sealed_read=False,
        result_sha256=sha(HERE/'RESULTS.json'),public_base_transfer_established=False)
    save(HERE/'COMPLETED_REVIEW.json',report)
    lines=['R47 '+result['status'],'Observed outer development4096; no fresh confirmation and no public0.480 comparison yet.']
    for name in ('original_two','uniform','context','per_view','metadata'):lines.append(name+': '+str(result['reports'][name]['all']))
    lines += ['Context-uniform: '+str(result['comparisons']['context']),'Correct weight assignment: '+str(result['comparisons']['context_vs_shuffled']),
        'Guards: '+str(result['guards']),'Context vs per_view: '+str(result['comparisons']['context_vs_per_view']),
        'Context vs metadata: '+str(result['comparisons']['context_vs_metadata']),result['next_action']]
    (HERE/'REVIEWED_RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    state('COMPLETE_AUDITED',active_process=False,pid=None,scientific_status=result['status']);log('AUDIT_COMPLETE',**report)

if __name__=='__main__':main()
