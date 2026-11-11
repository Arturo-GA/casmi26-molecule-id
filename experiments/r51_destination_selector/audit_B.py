import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r51_common import *
sys.path.insert(0,str(R49));from audit import independent_metric

def main():
    assert not (HERE/'B_REVIEW.json').exists();start=time.monotonic();pins=read(HERE/'TRAINING_FREEZE.json')['files']
    for p,h in pins.items():assert sha(ROOT/p)==h,p
    frozen=read(HERE/'B_PREDICTION_FREEZE.json');assert sha(HERE/'evaluation/B_predictions.npz')==frozen['sha256'];assert sha(HERE/'SELECTION_FREEZE.json')==frozen['selection_sha256']
    sel=read(HERE/'SELECTION_FREEZE.json');history=read(HERE/'A_history.json')
    for arm,models in sel['arms'].items():
        for seed,item in models.items():
            assert sha(ROOT/item['path'])==item['sha256'];entries=[x for x in history if x['seed']==int(seed)];candidate=[x for x in entries if x['arms'][arm]['selected']];assert item['epoch']==candidate[-1]['epoch'];assert abs(item['mrr25']-candidate[-1]['arms'][arm]['metrics']['mrr25'])<1e-12
    w=loadz(HERE/'evaluation/B_predictions.npz');m=loadz(HERE/'evaluation/B_metrics.npz');c=loadz(HERE/'cache/B_evaluation.npz');x=loadz(HERE/'cache/B_features.npz');raw=np.load(HERE/'cache/B_public_scores.npy');r=read(HERE/'B_RESULTS.json');count=0
    for wi,name in enumerate(m['names']):
        weights=w[str(name)];np.testing.assert_allclose(weights.sum(1),1,atol=2e-6,rtol=0);assert (weights>=0).all() and np.max(abs(weights[~x['valid']]),initial=0)==0
        for q,row in enumerate(weights):
            lo,hi=c['offsets'][q:q+2];s=(raw[lo:hi]*(row/row.sum(dtype=float))[None,:]).sum(1);values=np.full(int(c['group_count'][q]),-np.inf)
            for ix,value in zip(c['group_index'][lo:hi],s):values[int(ix)]=max(values[int(ix)],float(value))
            expected=independent_metric(values,int(c['truth'][q]));np.testing.assert_allclose(expected,m['metrics'][wi,q],atol=1e-12,rtol=0);count+=1
        for j,key in enumerate(('mrr25','top1','top3','recall25')):assert abs(float(m['metrics'][wi,:,j].mean())-r['reports'][str(name)][key])<1e-12
    result=dict(utc=utc(),status='AUDIT_PASSED',rankings_reconstructed=count,checkpoints_selection_replayed=12,source_pins_verified=len(pins),result_sha256=sha(HERE/'B_RESULTS.json'),seconds=time.monotonic()-start,sealed_read=False)
    save(HERE/'B_REVIEW.json',result);state('B_SCREEN_AUDITED',active_process=False,pid=None);log('B_REVIEW_PASS',**result)

if __name__=='__main__':main()
