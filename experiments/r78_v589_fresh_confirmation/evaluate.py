"""Evaluate locked, paired R78 predictions after the Kaggle run. No retraining."""
import json
from pathlib import Path
import numpy as np
def evaluate(report,selected,choices,clean,seal):
    assert seal(selected)=='d787498f10f73053fd4cf25007606aae21be79a76746dd9de7c9d22964f499b4'
    assert seal(choices)=='f20fc6406b990f7c7e8224ef51915765d1b8d83eddad2adf9c31bf7b2675c06d'
    assert seal(clean)=='9047bef0d18dd9fe98f2ed31b0ea7488fcef42161f010320c4f9739e0d3ab157'
    assert report['number']==40 and report['labels_used'] is False
    assert report['query_sha']=='59ebdf115e29e56b23fd509cb824534e45800629c8066dbdc2feacb7f8e09fbc'
    assert report['proposals_sha']==seal(clean['proposals'])
    rows=report['rows']
    assert set(rows)==set(selected) and len({v['scaffold'] for v in selected.values()})==40
    assert seal(rows)==report['lock']
    def position(lst,truth):return lst.index(truth)+1 if truth in lst else 0
    per=[]
    for q,r in sorted(rows.items()):
        y=selected[q];t=y['key'];base=r['baseline'];new=r['integrated'];c=choices[q]
        assert len(base)==len(new)==len(set(base))==len(set(new))==25 and base[:3]==new[:3]
        assert np.isfinite(r['library_max'])
        inserts=[k for k in c['strong'] if k not in base][:3] if c['donors']>=2 and r['library_max']<.9 else []
        assert r['inserted']==inserts and (base[:3]+inserts+base[3:])[:25]==new
        before=position(base,t);after=position(new,t)
        if y['withdrawn'] and t in inserts:assert t in c['generated']
        per.append(dict(query=q,stratum=y['stratum'],withdrawn=y['withdrawn'],base_rank=before,new_rank=after,
            generated=t in c['generated'],reachable=t in c['pool'],truth_in_proposals=t in c['strong'],
            donors=c['donors'],count_inserted=len(inserts),library_max=r['library_max']))
    def metrics(rs):
        scores={}
        for name in ['base_rank','new_rank']:
            rank=np.asarray([r[name] for r in rs]);scores[name]=dict(top1=int((rank==1).sum()),top3=int(((rank>0)&(rank<=3)).sum()),top25=int((rank>0).sum()),mrr=float(np.mean([1/v if v else 0. for v in rank])))
        rr=lambda n:1/n if n else 0.
        diff=np.array([rr(r['new_rank'])-rr(r['base_rank']) for r in rs])
        rng=np.random.default_rng(780487)
        ci=np.quantile(diff[rng.integers(len(rs),size=(10000,len(rs)))].mean(axis=1),[.025,.975]).tolist()
        return dict(n=len(rs),**scores,delta_mrr=float(diff.mean()),ci95=ci,
            top25_gain=sum(r['base_rank']==0 and r['new_rank']>0 for r in rs),
            top25_loss=sum(r['base_rank']>0 and r['new_rank']==0 for r in rs),
            changed_queries=sum(bool(r['count_inserted']) for r in rs),
            proposals_inserted=sum(r['count_inserted'] for r in rs),
            previously_missing=sum(r['base_rank']==0 for r in rs),
            missing_generated=sum(r['base_rank']==0 and r['generated'] for r in rs),
            missing_in_strong=sum(r['base_rank']==0 and r['truth_in_proposals'] for r in rs),
            missing_reachable=sum(r['base_rank']==0 and r['reachable'] for r in rs))
    groups=dict(all=per,NP=[r for r in per if r['stratum']=='NP'],transfer=[r for r in per if r['stratum']=='transfer'])
    groups.update({st+('_withdrawn' if w else '_intact'):[r for r in per if r['stratum']==st and r['withdrawn']==w] for st in ('NP','transfer') for w in (True,False)})
    assert [len(v) for v in groups.values()]==[40,24,16,16,8,8,8]
    return dict(lock=report['lock'],groups={k:metrics(v) for k,v in groups.items()},per=per)

if __name__=='__main__':
    import argparse,runpy
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions',type=Path,help='Frozen r78_predictions.json exported by Kaggle')
    args=parser.parse_args()
    report=json.loads(args.predictions.read_bytes())
    ns=runpy.run_path(str(Path(__file__).resolve().with_name('prepare_offline.py')))
    result=evaluate(report,ns['selected'],ns['choices78'],ns['bundle_clean'],ns['seal'])
    print(json.dumps(result,sort_keys=True,allow_nan=False))
