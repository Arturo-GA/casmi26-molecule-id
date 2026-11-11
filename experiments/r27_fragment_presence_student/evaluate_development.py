"""Predetermined closed-formula component evaluation, not full-system MRR@25."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

SEEDS=[27011,27012,27013];KINDS=['linear','descriptors','full'];EPS=1e-12

def match_indices(query,ions):
    if not len(ions) or not len(query):return np.zeros(0,np.int64)
    r=np.minimum(np.searchsorted(ions,query),len(ions)-1);l=np.maximum(r-1,0)
    ix=np.where(abs(ions[l]-query)<=abs(ions[r]-query),l,r)
    return np.unique(ix[abs(ions[ix]-query)<=np.maximum(.005,5e-6*np.maximum(query,ions[ix]))])

def rank(score,truth):
    # Pessimistic ties: equal scores place all tied decoys ahead of the answer.
    return 1+int(np.sum(np.delete(score,truth)>=score[truth]-EPS))

def paired_ci(delta,groups,seed=27031):
    labels=sorted(set(groups));ix={g:i for i,g in enumerate(labels)}
    gi=np.array([ix[g] for g in groups]);sums=np.bincount(gi,weights=delta,minlength=len(labels));counts=np.bincount(gi,minlength=len(labels))
    rng=np.random.default_rng(seed);draw=rng.integers(len(labels),size=(5000,len(labels)))
    values=sums[draw].sum(1)/counts[draw].sum(1)
    return dict(delta=float(np.mean(delta)),ci95=np.quantile(values,[.025,.975]).tolist(),clusters=len(labels),replicates=5000)

def main():
    began=time.monotonic();frozen=read(HERE/'development_prediction_freeze.json')
    assert frozen['outcomes_scored'] is False and frozen['panel_sha256']==sha(HERE/'inputs/development.json')
    for name,digest in frozen['files'].items():assert sha(HERE/name)==digest,name
    panel=read(HERE/'inputs/development.json');structures=read(HERE/'inputs/structures.json');index={s['key']:i for i,s in enumerate(structures)}
    offsets=np.load(HERE/'inputs/offsets.npy');masses=np.load(HERE/'inputs/ion_mass.npy',mmap_mode='r')
    ii=np.load(HERE/'results/development_ion_ids.npy');packed=np.load(HERE/'inputs/views.npz');viewmeta=read(HERE/'inputs/views.json')
    query_mz=packed['mz'];query_offsets=packed['offsets']
    viewindex={(v['molecule'],v['energy']):i for i,v in enumerate(viewmeta)}
    gold=[];scores={name:[] for name in ['uniform']+[f'{k}_{s}' for k in KINDS for s in SEEDS]};match=[];evidence=[]
    flat_candidates=[];candidate_offsets=[0]
    for q in panel:
        assert q['fold']==1;gold.append(q['candidate_keys'].index(q['key']));mid=index[q['key']];items=[]
        for key in q['candidate_keys']:
            ci=index[key];start,stop=offsets[ci:ci+2];a,b=np.searchsorted(ii,[start,stop]);assert np.array_equal(ii[a:b],np.arange(start,stop))
            candidate_mz=masses[start:stop];views=[]
            for e,energy in enumerate([20,40,60]):
                vi=viewindex[mid,energy];vs,ve=query_offsets[vi:vi+2];query=query_mz[vs:ve]
                matched=match_indices(query,candidate_mz);views.append((e,len(query),matched))
            items.append((a,b,views));flat_candidates.append(dict(query=q['key'],candidate=key,ions=int(stop-start)))
            if key==q['key']:
                evidence.append(dict(key=key,stratum=q['stratum'],ions=int(stop-start),peaks=[v[1] for v in views],matched=[len(v[2]) for v in views],
                    unique_ion_coverage=[len(v[2])/max(1,v[1]) for v in views]))
        match.append(items);candidate_offsets.append(len(flat_candidates))
        scores['uniform'].append(np.array([np.mean([len(m)/np.sqrt(max(1,b-a)*max(1,n)) for e,n,m in views]) for a,b,views in items]))
    for record in frozen['models']:
        p=np.load(HERE/record['predictions'])['p'];out=[]
        for items in match:
            out.append(np.array([np.mean([p[a:b,e][m].sum(dtype=np.float64)/np.sqrt(max(1e-30,np.square(p[a:b,e].astype(np.float64)).sum())*max(1,n))
                for e,n,m in views]) for a,b,views in items]))
        scores[record['name']]=out
    for kind in KINDS:scores[kind+'_ensemble']=[np.mean([scores[f'{kind}_{s}'][q] for s in SEEDS],axis=0) for q in range(len(panel))]
    np.savez_compressed(HERE/'results/development_scores.npz',offsets=np.array(candidate_offsets),**{k:np.concatenate(v) for k,v in scores.items()})
    save(HERE/'results/development_candidates.json',flat_candidates);save(HERE/'results/development_coverage.json',evidence)
    # Predictions/scores frozen before computing the first outcome metric.
    save(HERE/'development_score_freeze.json',dict(utc=utc(),code_sha256=sha(Path(__file__)),prediction_manifest_sha256=sha(HERE/'development_prediction_freeze.json'),
        files={f'results/{n}':sha(HERE/'results'/n) for n in ['development_scores.npz','development_candidates.json','development_coverage.json']},confirmation_query_read=False))
    ranks={name:np.array([rank(v,gold[q]) for q,v in enumerate(values)]) for name,values in scores.items()}
    metrics={};perquery=[]
    for name,rr in ranks.items():
        strata={}
        for st in sorted({p['stratum'] for p in panel}):
            sel=np.array([p['stratum']==st for p in panel]);strata[st]=dict(n=int(sel.sum()),mrr=float(np.mean(1/rr[sel])),top1=int(np.sum(rr[sel]==1)))
        metrics[name]=dict(mrr=float(np.mean(1/rr)),top1=int(np.sum(rr==1)),top3=int(np.sum(rr<=3)),
            top_score_ties=int(sum(np.sum(v>=v.max()-EPS)>1 for v in scores[name])),strata=strata)
    groups=[p['scaffold'] for p in panel];contrasts={};seed_pass=True
    fullmean=np.mean([1/ranks[f'full_{s}'] for s in SEEDS],axis=0)
    for baseline in ['linear','descriptors','uniform']:
        basemean=np.mean([1/ranks[f'{baseline}_{s}'] for s in SEEDS],axis=0) if baseline!='uniform' else 1/ranks['uniform']
        contrasts[baseline]=paired_ci(fullmean-basemean,groups)
        seed_deltas=[float(np.mean(1/ranks[f'full_{s}']-1/ranks[f'{baseline}_{s}' if baseline!='uniform' else baseline])) for s in SEEDS]
        contrasts[baseline]['seed_deltas']=seed_deltas;seed_pass &= all(v>0 for v in seed_deltas)
    for q,p in enumerate(panel):
        perquery.append(dict(key=p['key'],formula=p['formula'],scaffold=p['scaffold'],stratum=p['stratum'],candidate_count=len(p['candidate_keys']),
            ranks={name:int(rr[q]) for name,rr in ranks.items()}))
    transitions={}
    for baseline in ['linear_ensemble','descriptors_ensemble','uniform']:
        b=ranks[baseline]==1;f=ranks['full_ensemble']==1
        transitions[baseline]=dict(corrected=int(np.sum(f&~b)),damaged=int(np.sum(b&~f)),unchanged_correct=int(np.sum(f&b)))
    passed=seed_pass and all(v['ci95'][0]>0 for v in contrasts.values())
    result=dict(status='PASS_COMPONENT_DEVELOPMENT' if passed else 'COMPONENT_NOT_ESTABLISHED',utc=utc(),seconds=time.monotonic()-began,
        n=256,fold=1,metrics=metrics,contrasts_mean_seed_mrr=contrasts,top1_transitions_ensemble=transitions,
        inference=dict(true_candidate_injected=True,formula_oracle=True,measured_candidate_reference_used=False,full_base_tested=False,
            confirmation_query_read=False,learned_fragment_presence=True,claim='closed-formula candidate discrimination only'),
        candidate_counts=dict(min=min(len(p['candidate_keys']) for p in panel),max=max(len(p['candidate_keys']) for p in panel)),
        theoretical_peak_coverage_mean=float(np.mean([v for e in evidence for v in e['unique_ion_coverage']])),
        prediction_manifest_sha256=sha(HERE/'development_prediction_freeze.json'),score_manifest_sha256=sha(HERE/'development_score_freeze.json'))
    save(HERE/'results/development_per_query.json',perquery);save(HERE/'results/development_results.json',result)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
