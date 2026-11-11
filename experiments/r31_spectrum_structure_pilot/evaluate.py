"""First R31 outcome evaluation only after every fixed-arm prediction is frozen."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *

def metrics(scores,truth,valid):
    good=scores[valid];g=scores[truth];better=int(np.sum(good>g+1e-7));ties=int(np.sum(abs(good-g)<=1e-7))
    rr=float(np.mean([1/(better+j+1) for j in range(ties)]));top=1/ties if better==0 else 0.
    order=sorted(np.flatnonzero(valid),key=lambda i:(-float(scores[i]),i));rank=order.index(int(truth))+1
    return rr,top,rank,int(ties)

def main():
    begin=time.monotonic();assert not (HERE/'results/evaluation.json').exists(),'Do not silently re-evaluate/select variants'
    freeze=read(HERE/'prediction_freeze.json');assert sha(HERE/'results/predictions.npz')==freeze['predictions_sha256']
    manifest=read(HERE/'prepared_manifest.json');assert sha(HERE/'evaluation_answers.json')==manifest['evaluation_answers_sha256']
    save(HERE/'evaluation_open_receipt.json',dict(utc=utc(),prediction_freeze_sha256=sha(HERE/'prediction_freeze.json'),answers_sha256=manifest['evaluation_answers_sha256']))
    answers=read(HERE/'evaluation_answers.json');part=dict(np.load(HERE/'inputs/evaluation.npz'));z=np.load(HERE/'results/predictions.npz')
    by={a['query_index']:a for a in answers};rows=[by[int(q)] for q in part['query']];valid=part['candidates']>=0
    rr={};tops={};ranks={};ties={};summary={}
    for name in z.files:
        computed=np.array([metrics(s,r['gold'],v) for s,r,v in zip(z[name],rows,valid)])
        rr[name]=computed[:,0];tops[name]=computed[:,1];ranks[name]=computed[:,2].astype(int);ties[name]=computed[:,3].astype(int)
        summary[name]=dict(n=len(rows),mrr=float(rr[name].mean()),top1_expected=float(tops[name].sum()),top1_rate=float(tops[name].mean()),
            top1_deterministic=int((ranks[name]==1).sum()),top3_deterministic=int((ranks[name]<=3).sum()),truth_ties=int((ties[name]>1).sum()))
    groups=sorted({r['scaffold'] for r in rows});gi=np.array([groups.index(r['scaffold']) for r in rows]);counts=np.bincount(gi)
    rng=np.random.default_rng(31051);draw=rng.integers(len(groups),size=(5000,len(groups)));den=counts[draw].sum(1)
    contrasts={}
    for other in ['linear_ensemble','descriptors_ensemble','graph_ensemble','r28_ensemble','graph_aug_ensemble_swapped']:
        d=rr['graph_aug_ensemble']-rr[other];sums=np.bincount(gi,weights=d,minlength=len(groups));ci=np.quantile(sums[draw].sum(1)/den,[.025,.975])
        contrasts[other]=dict(delta_mrr=float(d.mean()),ci95=ci.tolist(),corrected_deterministic=int(((ranks[other]!=1)&(ranks['graph_aug_ensemble']==1)).sum()),
            damaged_deterministic=int(((ranks[other]==1)&(ranks['graph_aug_ensemble']!=1)).sum()))
    seed_deltas={kind:[float((rr[f'graph_aug_{s}']-rr[f'{kind}_{s}']).mean()) for s in [31011,31012,31013]] for kind in ['linear','descriptors','graph']}
    passed=all(contrasts[k+'_ensemble']['ci95'][0]>0 and min(seed_deltas[k])>0 for k in ['linear','descriptors']) and contrasts['graph_aug_ensemble_swapped']['ci95'][0]>0
    augmentation=contrasts['graph_ensemble']['ci95'][0]>0 and min(seed_deltas['graph'])>0
    per=[dict(query_index=int(q),key=r['key'],scaffold=r['scaffold'],formula=r['formula'],candidates=int(v.sum()),
        methods={name:dict(rr=float(rr[name][i]),top1_expected=float(tops[name][i]),rank=int(ranks[name][i]),ties=int(ties[name][i])) for name in z.files})
        for i,(q,r,v) in enumerate(zip(part['query'],rows,valid))]
    result=dict(status='PROMISING_COMPONENT_PILOT' if passed else 'COMPONENT_IMPROVEMENT_NOT_ESTABLISHED',utc=utc(),seconds=time.monotonic()-begin,
        n=len(rows),scaffolds=len(groups),metrics=summary,contrasts=contrasts,seed_deltas=seed_deltas,augmentation_established=bool(augmentation),
        random_mrr=float(np.mean([np.mean(1/np.arange(1,int(v.sum())+1)) for v in valid])),random_top1=float(np.mean(1/valid.sum(1))),
        interpretation='Closed real-isomer candidates, true structure present by construction, pilot not leaderboard/full-base gain',
        rare_P_B_Si_Se_I_queries=0,confirmation_reserved_read=False,submission=False,prediction_freeze_sha256=sha(HERE/'prediction_freeze.json'))
    save(HERE/'results/per_query.json',per);save(HERE/'results/evaluation.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='metrics'},indent=2),flush=True)
    print(json.dumps({k:v for k,v in summary.items() if 'ensemble' in k},indent=2),flush=True)

if __name__=='__main__':main()
