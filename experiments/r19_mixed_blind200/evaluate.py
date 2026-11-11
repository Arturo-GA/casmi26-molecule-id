"""One-time confirmation evaluation. No test-dependent changes to rankings permitted."""
from common import *
from datetime import datetime,timezone
import math
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key
assert not (HERE/'evaluation.json').exists(),'Confirmation already evaluated; no overwrite'
frozen=read(HERE/'freeze.json');assert frozen['status']=='FROZEN_BEFORE_CONFIRMATION'
for rel,digest in frozen['hashes'].items():assert sha(HERE/rel)==digest,rel
prep=read(HERE/'preparation_audit.json')
for rel,digest in prep['hashes'].items():assert sha(HERE/rel)==digest,rel
assert sha(HERE/'sealed/confirmation_answers.json')==frozen['confirmation_answers_sha256']
pred=read(HERE/'frozen_predictions.json');ret=read(HERE/'retrieval.json');cat=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');bykey={m['key']:m for m in cat};bysmi={m['smiles']:m for m in cat}
cal=read(HERE/'calibration.json');policy=cal['policy'];config=read(HERE/'technical_config.json')
# Independent identity-key normalization on every candidate ranked by any arm.
checked={s for methods in pred.values() for ranking in methods.values() for s in ranking}
for smi in checked:assert metric_key(smi)==bysmi[smi]['key']
save(HERE/'unblind_event.json',dict(utc=datetime.now(timezone.utc).isoformat(),freeze_utc=frozen['utc'],freeze_sha256=sha(HERE/'freeze.json'),verified_frozen_artifacts=len(frozen['hashes']),independent_candidate_key_checks=len(checked),evaluation_code_sha256=sha(Path(__file__))))
# FIRST confirmation answer access: all choices and all predictions are already frozen.
answers=read(HERE/'sealed/confirmation_answers.json');dev=read(HERE/'sealed/development_answers.json');assert len(answers)==200 and len(dev)==100 and not set(answers)&set(dev)
for fld in ('key','formula','scaffold'):assert not {a[fld] for a in answers.values()}&{a[fld] for a in dev.values()}
rows=[]
for mid,ans in answers.items():
    assert metric_key(ans['smiles'])==ans['key'];methods={}
    for name,ranking in pred[mid].items():
        rank=next((i+1 for i,s in enumerate(ranking) if bysmi[s]['key']==ans['key']),None)
        methods[name]=dict(rank=rank,top1=rank==1,top3=rank is not None and rank<=3,mrr25=1/rank if rank else 0.,prediction=ranking[0] if ranking else None)
    retrieval={}
    for name,r in ret[mid]['policies'].items():
        true=[c for c in r['candidates'] if cat[c['index']]['key']==ans['key']]
        retrieval[name]=dict(retrieved=bool(true),candidates=len(r['candidates']),uncapped=r['uncapped_count'],truncated=r['truncated'],true_origin=true[0]['origin'] if true else None,
            same_formula=sum(cat[c['index']]['formula']==ans['formula'] for c in r['candidates']))
    normal=ret[mid]['neutral_masses'];mass=bykey[ans['key']]['mass'];direct=min(abs(mass-x)/x*1e6 for x in normal);water=min(abs(mass-x-18.010564684)/(x+18.010564684)*1e6 for x in normal)
    medppm=abs(mass-np.median(normal))/np.median(normal)*1e6
    ppm=25 if policy in ('R2','R4') else 50 if policy in ('R3','R5') else 10
    uncapped=medppm<=10 or direct<=ppm or (policy in ('R4','R5') and water<=ppm)
    reason='present' if retrieval[policy]['retrieved'] else 'candidate_cap' if uncapped else 'outside_mass_hypotheses'
    rows.append(dict(query_id=mid,**ans,methods=methods,retrieval=retrieval,true_precursor_errors=dict(median_ppm=float(medppm),best_view_ppm=direct,best_water_ppm=water),expanded_retrieval_status=reason))
names=list(rows[0]['methods'])
def wilson(k,n):
    if not n:return None
    z=1.959963984540054;p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [c-h,c+h]
def metrics(rs):
    result={}
    for name in names:
        n=len(rs);k=sum(r['methods'][name]['top1'] for r in rs)
        result[name]=dict(n=n,top1=k,top3=sum(r['methods'][name]['top3'] for r in rs),accuracy=k/n if n else None,mrr25=float(np.mean([r['methods'][name]['mrr25'] for r in rs])) if n else None,accuracy_wilson95=wilson(k,n))
    return result
def compare(rs,new,old):
    n=len(rs);corrected=[r['query_id'] for r in rs if r['methods'][new]['top1'] and not r['methods'][old]['top1']];damaged=[r['query_id'] for r in rs if r['methods'][old]['top1'] and not r['methods'][new]['top1']]
    d=np.array([r['methods'][new]['mrr25']-r['methods'][old]['mrr25'] for r in rs]);rng=np.random.default_rng(config['report']['bootstrap_seed']);nb=config['report']['bootstrap_replicates']
    ci=np.quantile(d[rng.integers(0,n,size=(nb,n))].mean(1),[.025,.975]).tolist()
    groups=collections.defaultdict(list)
    for r,v in zip(rs,d):groups[r['scaffold']].append(v)
    scafci=None
    if len(groups)>1:
        sums=np.array([sum(v) for v in groups.values()]);counts=np.array([len(v) for v in groups.values()]);ix=rng.integers(0,len(groups),size=(nb,len(groups)));means=sums[ix].sum(1)/counts[ix].sum(1);scafci=np.quantile(means,[.025,.975]).tolist()
    return dict(n=n,new=new,old=old,corrected=corrected,damaged=damaged,net_top1=len(corrected)-len(damaged),mrr_difference=float(d.mean()),paired_bootstrap95=ci,scaffold_bootstrap95=scafci,scaffolds=len(groups),
        exploratory_gate_pass=bool(ci[0]>0 and (scafci is None or scafci[0]>0) and len(corrected)>=len(damaged)))
pairs={'retrieval_physical':('expanded_coverage','original_coverage'),'signal_same_pool':('expanded_exact_blend','expanded_coverage'),'combined_physical':('expanded_exact_blend','original_coverage'),
       'signal_vs_permutation':('expanded_exact_blend','expanded_permuted_blend'),'retrieval_neural':('expanded_R13_8601','original_R13_8601'),'signal_neural':('expanded_fused_8601','expanded_R13_8601'),'combined_neural':('expanded_fused_8601','original_R13_8601')}
for seed in (8602,8603):pairs['combined_neural_'+str(seed)]=(f'expanded_fused_{seed}',f'original_R13_{seed}')
comparisons={name:compare(rows,*pair) for name,pair in pairs.items()}
subsets={'common':[r for r in rows if not r['rare']],'rare':[r for r in rows if r['rare']]}
subsets.update({'element_'+e:[r for r in rows if e in r['elements']] for e in sorted(TARGET)})
subsets.update({'source_'+s:[r for r in rows if r['source']==s] for s in sorted({r['source'] for r in rows})})
subsets.update({'novelty_'+s:[r for r in rows if r['novelty']==s] for s in sorted({r['novelty'] for r in rows})})
subsets.update({'same_formula_multiple':[r for r in rows if r['retrieval'][policy]['same_formula']>1],'same_formula_single':[r for r in rows if r['retrieval'][policy]['same_formula']==1]})
submetrics={name:metrics(rs) for name,rs in subsets.items() if rs}
groupcomparisons={name:{pair:compare(rs,*pairs[pair]) for pair in ('retrieval_physical','signal_same_pool','combined_physical','combined_neural')} for name,rs in subsets.items() if name in ('common','rare') and rs}
retrieval_summary={n:dict(n=200,retrieved=sum(r['retrieval'][n]['retrieved'] for r in rows),mean_candidates=float(np.mean([r['retrieval'][n]['candidates'] for r in rows])),median_candidates=float(np.median([r['retrieval'][n]['candidates'] for r in rows])),truncated_queries=sum(r['retrieval'][n]['truncated']>0 for r in rows),empty_queries=sum(r['retrieval'][n]['candidates']==0 for r in rows)) for n in ('R0','R1','R2','R3','R4','R5')}
result=dict(status='COMPLETE_CONFIRMATION_FROZEN',utc=datetime.now(timezone.utc).isoformat(),experiment='R19',n=200,development_n=100,selected_policy=policy,alpha=cal['alpha'],rrf_weight=cal['rrf_weight'],
    metrics=metrics(rows),comparisons=comparisons,subgroup_comparisons=groupcomparisons,subgroup_metrics=submetrics,retrieval=retrieval_summary,
    recovered=[r['query_id'] for r in rows if not r['retrieval']['R0']['retrieved'] and r['retrieval'][policy]['retrieved']],missing=[r['query_id'] for r in rows if not r['retrieval'][policy]['retrieved']],
    sampling=read(HERE/'sealed/sampling_summary.json'),audit=dict(candidate_metric_key_checks=len(checked),answer_metric_key_checks=200,no_development_confirmation_key_formula_scaffold_overlap=True),
    limits=['200 identity-new queries from fixed public-library catalogue; rare-element enrichment60/200, not Kaggle prevalence.',
        'Only selected development and confirmation molecules are formula/scaffold-disjoint; not a globally partitioned catalogue.',
        'Previously eligible candidate structures can have appeared as R6 negatives; query novelty is not a de-novo structural generalization claim.',
        'All truth identities are in the catalogue by sampling design; retrieval may fail. No testing of absent-catalogue generation.',
        'Frozen R13 and physical-coverage comparisons; NOT full MIDX0.479 or hidden-test/medal estimates.',
        'Automated procedural blinding in one workspace, not a physically isolated external study.',
        'Intervals exploratory/descriptive for enriched sample; rare-element subgroups small; no new model training.'],cases=rows)
save(HERE/'evaluation.json',result)
assert sha(HERE/'frozen_predictions.json')==frozen['hashes']['frozen_predictions.json']
print(json.dumps({k:v for k,v in result.items() if k in ('status','n','selected_policy','alpha','rrf_weight','metrics','comparisons','retrieval','recovered','missing','sampling')},ensure_ascii=False,indent=2))
