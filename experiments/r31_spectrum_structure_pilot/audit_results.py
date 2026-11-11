"""Reconcile frozen pipeline, identities, expected ties and paired statistics."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *

def main():
    start=time.monotonic();result=read(HERE/'results/evaluation.json');freeze=read(HERE/'prediction_freeze.json');pins=0
    for name,digest in read(HERE/'run_freeze.json')['code'].items():assert sha(HERE/name)==digest;pins+=1
    for path,digest in freeze['pins'].items():assert sha(path)==digest;pins+=1
    for name,digest in read(HERE/'prepared_manifest.json')['files'].items():assert sha(HERE/'inputs'/name)==digest;pins+=1
    assert sha(HERE/'results/predictions.npz')==freeze['predictions_sha256'];pins+=1
    assert freeze['utc']<read(HERE/'evaluation_open_receipt.json')['utc']<result['utc']
    assert read(HERE/'checks/numerical_audit.json')['status']=='PASS_CPU_REPLAY'
    answers=read(HERE/'evaluation_answers.json');by={r['query_index']:r for r in answers};part=dict(np.load(HERE/'inputs/evaluation.npz'))
    molecules=read(HERE/'inputs/molecules.json');z=np.load(HERE/'results/predictions.npz');per=read(HERE/'results/per_query.json');rr={};top={};checked=0
    for i,q in enumerate(part['query']):
        a=by[int(q)];cs=[int(c) for c in part['candidates'][i] if c>=0]
        assert [molecules[c]['key'] for c in cs]==a['candidate_keys']
        assert molecules[cs[a['gold']]]['key']==a['key'];assert per[i]['key']==a['key']
    for name in z.files:
        values=[];hits=[];deterministic=0
        for i,q in enumerate(part['query']):
            a=by[int(q)];n=int(np.sum(part['candidates'][i]>=0));s=z[name][i,:n];g=a['gold']
            higher=[j for j in range(n) if s[j]>s[g]+1e-7];equal=[j for j in range(n) if abs(s[j]-s[g])<=1e-7]
            expected=sum(1/(len(higher)+k+1) for k in range(len(equal)))/len(equal)
            hit=1/len(equal) if not higher else 0.
            order=sorted(range(n),key=lambda j:(-float(s[j]),j));rank=order.index(g)+1
            assert abs(per[i]['methods'][name]['rr']-expected)<1e-12
            assert abs(per[i]['methods'][name]['top1_expected']-hit)<1e-12
            assert per[i]['methods'][name]['rank']==rank
            values.append(expected);hits.append(hit);deterministic+=rank==1;checked+=1
        assert abs(np.mean(values)-result['metrics'][name]['mrr'])<1e-12
        assert abs(sum(hits)-result['metrics'][name]['top1_expected'])<1e-12
        assert deterministic==result['metrics'][name]['top1_deterministic']
        rr[name]=np.array(values);top[name]=np.array(hits)
    groups=sorted({a['scaffold'] for a in answers});gi=np.array([groups.index(by[int(q)]['scaffold']) for q in part['query']]);counts=np.bincount(gi)
    rivals=list(result['contrasts']);totals=np.stack([np.bincount(gi,weights=rr['graph_aug_ensemble']-rr[k],minlength=len(groups)) for k in rivals],axis=1)
    rng=np.random.default_rng(31051);boot=[]
    for _ in range(5000):
        frequencies=np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups));boot.append(frequencies@totals/(frequencies@counts))
    ci=np.quantile(boot,[.025,.975],axis=0)
    for j,name in enumerate(rivals):np.testing.assert_allclose(ci[:,j],result['contrasts'][name]['ci95'],rtol=0,atol=1e-12)
    passed=all(result['contrasts'][k+'_ensemble']['ci95'][0]>0 and min(result['seed_deltas'][k])>0 for k in ['linear','descriptors']) and result['contrasts']['graph_aug_ensemble_swapped']['ci95'][0]>0
    assert (result['status']=='PROMISING_COMPONENT_PILOT')==passed
    details=dict(status='PASS_RESULT_AUDIT',utc=utc(),seconds=time.monotonic()-start,pins=pins,query_method_metrics=checked,
        bootstrap_contrasts=len(rivals),queries=len(answers),scaffolds=len(groups),confirmation_reserved_read=False)
    save(HERE/'checks/result_audit.json',details);print(json.dumps(details,indent=2),flush=True)

if __name__=='__main__':main()
