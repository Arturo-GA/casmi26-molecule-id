"""Verify downloaded GPU artifacts against frozen inputs; no training/selection."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import hashlib,json,shutil
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;REMOTE=HERE/'remote_output';UP=HERE/'upload';OUT=HERE/'results'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rr(r):return np.where(r<=25,1./r,0.)

def main():
    OUT.mkdir(exist_ok=True)
    m=json.loads((REMOTE/'metrics.json').read_text())
    assert m['status']=='COMPLETE' and m['gpu']=='Tesla T4'
    assert m['kernel_sha256']==sha(HERE/'kernel.py')
    assert m['input_manifest_sha256']==sha(UP/'input_manifest.json')
    panel=json.loads((UP/'panel.json').read_text())
    mapping=json.loads((REMOTE/'evaluation_ids.json').read_text())
    a=np.load(UP/'r2_inputs.npz');ranks=np.load(REMOTE/'ranks.npz');scores=np.load(REMOTE/'scores.npz')
    observations={};checks=0;tie_changes=0
    for split in ('evaluation','riken_transfer'):
        ix=np.array([i for i,r in enumerate(panel) if r['split']==split]);count=np.diff(a['offsets'])[ix]
        assert mapping[split]==[panel[i] for i in ix]
        offsets=np.r_[0,np.cumsum(count)]
        observed={}
        for arm in ('ordered','unordered','proxy','random'):
            for seed in (7301,7302,7303):
                name=f'{split}_{arm}_{seed}';expected=[]
                for j,i in enumerate(ix):
                    s=scores[name][offsets[j]:offsets[j+1]];t=a['truth'][i]
                    rank=1+int(np.sum(np.delete(s,t)>=s[t]-1e-7));expected.append(rank)
                    tie_changes+=int(rank!=1+np.sum(np.delete(s,t)>=s[t]-1e-10))
                assert np.array_equal(expected,ranks[name]);checks+=len(expected)
            v=np.stack([rr(ranks[f'{split}_{arm}_{s}']) for s in (7301,7302,7303)])
            assert abs(v.mean()-m['panels'][split+'/all']['arms'][arm]['mrr25'])<1e-12
            observed[arm]=v
        per_seed=[]
        for seed in (7301,7302,7303):
            o=ranks[f'{split}_ordered_{seed}'];u=ranks[f'{split}_unordered_{seed}']
            per_seed.append(dict(seed=seed,gained_top1=int(((o==1)&(u>1)).sum()),
                                  lost_top1=int(((u==1)&(o>1)).sum())))
        disagree=a['proxy_sign'][ix]<0
        delta=(observed['ordered']-observed['unordered']).mean(0)
        observations[split]=dict(n=len(ix),proxy_order_agreement=float((~disagree).mean()),
            n_proxy_disagreement=int(disagree.sum()),
            posthoc_delta_on_proxy_agreement=float(delta[~disagree].mean()) if (~disagree).any() else None,
            posthoc_delta_on_proxy_disagreement=float(delta[disagree].mean()) if disagree.any() else None,
            per_seed_gains_losses=per_seed,
            hard_mrr25={arm:m['panels'][split+'/hard']['arms'][arm]['mrr25'] for arm in ('ordered','unordered','proxy')})
    checkpoints=[REMOTE/f'model_{arm}_{seed}.pt' for arm in ('ordered','unordered','proxy','random') for seed in (7301,7302,7303)]
    assert all(p.exists() and p.stat().st_size>0 for p in checkpoints)
    artifact_hashes={p.name:sha(p) for p in REMOTE.iterdir() if p.is_file()}
    result=dict(status='PASS',ranks_independently_recomputed=checks,
                rank_changes_with_1e_10_vs_1e_7_tie_threshold=tie_changes,
                checkpoints_verified_present=len(checkpoints),observations=observations,artifact_sha256=artifact_hashes)
    (OUT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    for name in ('metrics.json','preflight.json','resource_plan.json','selection.json','evaluation_ids.json'):
        shutil.copyfile(REMOTE/name,OUT/name)
    print(json.dumps(dict(status=result['status'],ranks_checked=checks,tie_threshold_changes=tie_changes,observations=observations),indent=2))

if __name__=='__main__':main()
