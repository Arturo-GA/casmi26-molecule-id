"""Same fixed R27 task/scoring; evaluate relative to every frozen initial model."""
import sys,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
spec=importlib.util.spec_from_file_location('r27_metrics',R27/'evaluate_development.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
SEEDS=[27011,27012,27013];KINDS=['linear','descriptors','full']

def main():
    began=time.monotonic();frozen=read(HERE/'development_prediction_freeze.json')
    for name,digest in frozen['files'].items():assert sha(HERE/name)==digest
    assert frozen['panel_sha256']==sha(R27/'inputs/development.json')
    oldfreeze=read(R27/'development_score_freeze.json')
    for name,digest in oldfreeze['files'].items():assert sha(R27/name)==digest
    panel=read(R27/'inputs/development.json');structures=read(R27/'inputs/structures.json');index={s['key']:i for i,s in enumerate(structures)}
    offsets=np.load(R27/'inputs/offsets.npy');masses=np.load(R27/'inputs/ion_mass.npy',mmap_mode='r');ii=np.load(R27/'results/development_ion_ids.npy')
    packed=np.load(R27/'inputs/views.npz');mz=packed['mz'];vo=packed['offsets'];vm=read(R27/'inputs/views.json');vi={(v['molecule'],v['energy']):i for i,v in enumerate(vm)}
    old=np.load(R27/'results/development_scores.npz');so=old['offsets'];oldscore={name:[old[name][so[q]:so[q+1]] for q in range(len(panel))] for name in old.files if name!='offsets'}
    matches=[]
    for q in panel:
        items=[]
        for key in q['candidate_keys']:
            ci=index[key];a,b=offsets[ci:ci+2];pa,pb=np.searchsorted(ii,[a,b]);assert np.array_equal(ii[pa:pb],np.arange(a,b));views=[]
            for e,energy in enumerate([20,40,60]):
                v=vi[index[q['key']],energy];query=mz[vo[v]:vo[v+1]];views.append((e,len(query),m.match_indices(query,masses[a:b])))
            items.append((pa,pb,views))
        matches.append(items)
    scores={'uniform':oldscore['uniform'],**{'initial_'+name:v for name,v in oldscore.items() if name!='uniform'}}
    for record in frozen['models']:
        p=np.load(HERE/record['predictions'])['p'];out=[]
        for items in matches:
            out.append(np.array([np.mean([p[a:b,e][mi].sum(dtype=np.float64)/np.sqrt(max(1e-30,np.square(p[a:b,e].astype(np.float64)).sum())*max(1,n))
                for e,n,mi in views]) for a,b,views in items]))
        scores[record['name']]=out
    for kind in KINDS:scores[kind+'_ensemble']=[np.mean([scores[f'{kind}_{seed}'][q] for seed in SEEDS],axis=0) for q in range(len(panel))]
    np.savez_compressed(HERE/'results/development_scores.npz',offsets=so,**{name:np.concatenate(v) for name,v in scores.items()})
    save(HERE/'development_score_freeze.json',dict(utc=utc(),code_sha256=sha(Path(__file__)),metric_code_sha256=sha(R27/'evaluate_development.py'),
        prediction_manifest_sha256=sha(HERE/'development_prediction_freeze.json'),files={'results/development_scores.npz':sha(HERE/'results/development_scores.npz')},confirmation_query_read=False))
    ranks={name:np.array([m.rank(v,q['candidate_keys'].index(q['key'])) for q,v in zip(panel,values)]) for name,values in scores.items()};metrics={}
    for name,rr in ranks.items():
        strata={}
        for st in sorted({q['stratum'] for q in panel}):
            select=np.array([q['stratum']==st for q in panel]);strata[st]=dict(n=int(select.sum()),mrr=float(np.mean(1/rr[select])),top1=int(np.sum(rr[select]==1)))
        metrics[name]=dict(mrr=float(np.mean(1/rr)),top1=int(np.sum(rr==1)),top3=int(np.sum(rr<=3)),
            top_score_ties=int(sum(np.sum(v>=v.max()-1e-12)>1 for v in scores[name])),strata=strata)
    full=np.mean([1/ranks[f'full_{seed}'] for seed in SEEDS],axis=0);groups=[q['scaffold'] for q in panel];contrasts={};passed=True
    for baseline in ['linear','descriptors','initial_full']:
        base=np.mean([1/ranks[f'{baseline}_{s}'] for s in SEEDS],axis=0);contrast=m.paired_ci(full-base,groups,seed=28031)
        contrast['seed_deltas']=[float(np.mean(1/ranks[f'full_{s}']-1/ranks[f'{baseline}_{s}'])) for s in SEEDS]
        passed &= contrast['ci95'][0]>0 and all(v>0 for v in contrast['seed_deltas']);contrasts[baseline]=contrast
    transitions={}
    for baseline in ['linear_ensemble','descriptors_ensemble','initial_full_ensemble','uniform']:
        b=ranks[baseline]==1;f=ranks['full_ensemble']==1;transitions[baseline]=dict(corrected=int(np.sum(f&~b)),damaged=int(np.sum(b&~f)),unchanged_correct=int(np.sum(f&b)))
    perquery=[dict(key=q['key'],formula=q['formula'],scaffold=q['scaffold'],stratum=q['stratum'],candidate_count=len(q['candidate_keys']),ranks={name:int(v[i]) for name,v in ranks.items()}) for i,q in enumerate(panel)]
    result=dict(status='PASS_COMPONENT_DEVELOPMENT' if passed else 'COMPONENT_NOT_ESTABLISHED',utc=utc(),seconds=time.monotonic()-began,n=256,fold=1,
        metrics=metrics,contrasts_mean_seed_mrr=contrasts,top1_transitions_ensemble=transitions,
        inference=dict(formula_oracle=True,true_candidate_injected=True,development_panel_previously_observed=True,confirmation_query_read=False,full_base_tested=False,submission=False),
        prediction_manifest_sha256=sha(HERE/'development_prediction_freeze.json'),score_manifest_sha256=sha(HERE/'development_score_freeze.json'))
    save(HERE/'results/development_per_query.json',perquery);save(HERE/'results/development_results.json',result)
    print(json.dumps({**{k:v for k,v in result.items() if k!='metrics'},'metrics':{k:v for k,v in metrics.items() if 'ensemble' in k or k=='uniform'}},indent=2),flush=True)

if __name__=='__main__':main()
