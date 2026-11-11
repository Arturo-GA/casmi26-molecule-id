"""Synthetic tests of conservative selection, aliases, and per-query score paths."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from core import *
from experiment import choose_weight

def main():
    # Composition can recover the correct candidate; same counts preserve fp order.
    features=dict(offsets=np.array([0,3]),keys=np.array([10,20,30]),fp=np.array([3.,2.,1.]),
        scale=np.array([1.]),penalties=np.array([[4.,4.,4.,0.,0.],[0.,0.,0.,0.,4.],[2.,2.,2.,0.,2.]]),
        base_ids=np.array([10,20,30]),base_scores=np.array([3.,2.,1.]),base_offsets=np.array([0,3]))
    ids,s=query_scores(features,0,'spectral_counts',1.);v,rank=rank_metrics(ids,s,20)
    assert rank==1 and v[0]==1
    ids,control=query_scores(features,0,'permuted_counts',1.);v,rank=rank_metrics(ids,control,20)
    assert rank>1
    features['penalties'][:]=2.
    for weight in LAMBDAS[1:]:
        ids,s=query_scores(features,0,'spectral_counts',weight)
        assert np.array_equal(np.argsort(-s),[0,1,2])
    # A larger global gain that harms the rare stratum must not win selection.
    base=np.zeros((40,7));base[:,0]=.5;base[:,3]=1.
    grids=np.repeat(base[None,:,:],len(LAMBDAS),axis=0);rare=np.arange(40)<20
    grids[1:,~rare,0]=1.;grids[1:,rare,0]=1/3
    index,_=choose_weight(grids,base,rare);assert index==0
    # Tiny gain is suppressed; a robust gain passes and ties prefer smallest lambda.
    grids=np.repeat(base[None,:,:],len(LAMBDAS),axis=0);grids[1:,:,0]+=.001
    assert choose_weight(grids,base,rare)[0]==0
    grids[1:,:,0]=.6;assert choose_weight(grids,base,rare)[0]==1
    # Same combined-score max is used for aliases, not independently cherry-picked components.
    features=dict(offsets=np.array([0,3]),keys=np.array([10,10,20]),fp=np.array([10.,0.,2.]),scale=np.array([1.]),
        penalties=np.repeat(np.array([[100.],[0.],[1.]]),5,axis=1))
    ids,s=query_scores(features,0,'spectral_counts',1.);assert s.tolist()==[0.,1.]
    # All caches are genuine R35 catalogue and audited R34 predictions.
    cm=read(R35/'catalogue/manifest.json')
    for name,digest in cm['files'].items():assert sha(R35/'catalogue'/name)==digest
    for panel in ('internal','development'):
        p=prediction_path(panel,'pretrained','logits');m=read(prediction_manifest(panel,'pretrained'))
        assert sha(p)==m['files'][p.relative_to(R34).as_posix()]
    save(HERE/'checks/pipeline.json',dict(status='PASS',utc=utc(),synthetic_cases=7,
        checks=['composition improvement','matched-composition invariance','permuted harm','rare guard','minimum gain','tie simpler weight','combined alias maximum'],
        source_hashes_verified=True,R36_scientific_outcomes_seen=False))
    log('R36_PIPELINE_PASS')

if __name__=='__main__':main()
