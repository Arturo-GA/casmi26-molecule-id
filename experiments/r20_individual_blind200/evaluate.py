"""One-time evaluation after all200 individual rationales and choices are frozen."""
from common import *
from datetime import datetime,timezone
import math
from rdkit import rdBase
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key

start=time.monotonic();assert not (HERE/'evaluation.json').exists(),'Evaluation cannot be overwritten'
assert not (HERE/'unblind_event.json').exists(),'One-time unblinding only'
freeze=read(HERE/'final_freeze.json');assert freeze['status']=='FROZEN_ALL_200_BEFORE_ANSWERS'
for rel,digest in freeze['hashes'].items():assert sha(HERE/rel)==digest,rel
assert rdBase.rdkitVersion=='2026.03.3'
pred=read(HERE/'predictions_frozen.json');auto=read(HERE/'automatic_rankings.json');ret=read(HERE/'retrieval.json')
cat=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');bysmi={c['smiles']:c for c in cat};bykey={c['key']:c for c in cat}
assert len(bykey)==len(cat)==len(bysmi)
dossiers={mid:read(HERE/'dossiers'/f'{mid}.json') for mid in pred}
properties={mid:{c['candidate_id']:c for c in d['candidates']} for mid,d in dossiers.items()}
unique_smiles=sorted({c['smiles'] for d in dossiers.values() for c in d['candidates']})
for i,smi in enumerate(unique_smiles,1):
    assert metric_key(smi)==bysmi[smi]['key'],smi
    if i%5000==0:print('Candidate-key validation',i,'/',len(unique_smiles),flush=True)
for mid,props in properties.items():
    assert len({bysmi[c['smiles']]['key'] for c in props.values()})==len(props),'Equivalent candidates duplicated'
save(HERE/'unblind_event.json',dict(utc=datetime.now(timezone.utc).isoformat(),freeze_utc=freeze['utc'],freeze_sha256=sha(HERE/'final_freeze.json'),
    verified_artifacts=len(freeze['hashes']),independent_candidate_key_checks=len(unique_smiles),evaluation_code_sha256=sha(Path(__file__))))
# First assistant-facing R20 answer access happens only after the event above.
answers=read(HERE/'sealed/answer_key.json');assert set(answers)==set(pred)==set(auto) and len(answers)==200
state=read(HERE/'state.json');state.update(status='EVALUATING_FROZEN_PREDICTIONS',answers_opened=True);save(HERE/'state.json',state)
rows=[]
for mid,ans in answers.items():
    assert metric_key(ans['smiles'])==ans['key']
    props=properties[mid];choice=pred[mid];methods={}
    rankings={'individual_mixed25':choice['ranking'],'individual_prefix3':choice['prefix'][:3],**{name:v[:25] for name,v in auto[mid].items()}}
    for name,ranking in rankings.items():
        keys=[bysmi[props[c]['smiles']]['key'] for c in ranking]
        assert len(keys)==len(set(keys))
        rank=next((i+1 for i,k in enumerate(keys) if k==ans['key']),None)
        methods[name]=dict(rank=rank,top1=rank==1,top3=rank is not None and rank<=3,mrr25=1/rank if rank else 0.,
            prediction=ranking[0] if ranking else None,smiles=props[ranking[0]]['smiles'] if ranking else None)
    retrieval={}
    for name,r in ret[mid]['policies'].items():
        true=[c for c in r['candidates'] if cat[c['index']]['key']==ans['key']]
        retrieval[name]=dict(retrieved=bool(true),candidates=len(r['candidates']),uncapped=r['uncapped_count'],truncated=r['truncated'],
            true_origin=true[0]['origin'] if true else None,same_formula=sum(cat[c['index']]['formula']==ans['formula'] for c in r['candidates']))
    normal=ret[mid]['neutral_masses'];mass=bykey[ans['key']]['mass'];direct=min(abs(mass-x)/x*1e6 for x in normal);water=min(abs(mass-x-18.010564684)/(x+18.010564684)*1e6 for x in normal);median=abs(mass-np.median(normal))/np.median(normal)*1e6
    uncapped=median<=10 or direct<=25 or water<=25
    true_ids=[cid for cid,c in props.items() if bysmi[c['smiles']]['key']==ans['key']]
    top=choice['prefix'][0] if choice['prefix'] else None
    base=auto[mid]['original_R13_8601'][0] if auto[mid]['original_R13_8601'] else None
    cov=auto[mid]['original_coverage'][0] if auto[mid]['original_coverage'] else None
    rows.append(dict(case_id=mid,**ans,methods=methods,retrieval=retrieval,true_candidate_ids=true_ids,
        choice=choice,selected_origin=props[top]['origin'] if top else None,changed_vs_primary=top!=base,changed_vs_coverage=top!=cov,
        true_precursor_errors=dict(median_ppm=float(median),best_view_ppm=direct,best_water_ppm=water),
        expanded_retrieval_status='present' if true_ids else 'candidate_cap' if uncapped else 'outside_mass_hypotheses'))
names=list(rows[0]['methods'])
def wilson(k,n):
    if not n:return None
    z=1.959963984540054;p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [c-half,c+half]
def metrics(rs):
    result={};n=len(rs)
    for name in names:
        k=sum(r['methods'][name]['top1'] for r in rs)
        result[name]=dict(n=n,top1=k,top3=sum(r['methods'][name]['top3'] for r in rs),accuracy=k/n if n else None,
            mrr25=float(np.mean([r['methods'][name]['mrr25'] for r in rs])) if n else None,accuracy_wilson95=wilson(k,n))
    return result
cfg=read(HERE/'technical_config.json')['report']
def compare(rs,other):
    new='individual_mixed25';n=len(rs)
    good=[r['case_id'] for r in rs if r['methods'][new]['top1'] and not r['methods'][other]['top1']]
    bad=[r['case_id'] for r in rs if r['methods'][other]['top1'] and not r['methods'][new]['top1']]
    different=[r['case_id'] for r in rs if r['methods'][new]['prediction']!=r['methods'][other]['prediction']]
    bootstrap={};groups=collections.defaultdict(list)
    for i,r in enumerate(rs):groups[r['scaffold']].append(i)
    rng=np.random.default_rng(cfg['bootstrap_seed']);nb=cfg['bootstrap_replicates'];ix=rng.integers(0,n,size=(nb,n));gix=rng.integers(0,len(groups),size=(nb,len(groups)));counts=np.array([len(v) for v in groups.values()])
    for metric in ('top1','mrr25'):
        dif=np.array([float(r['methods'][new][metric])-float(r['methods'][other][metric]) for r in rs]);sums=np.array([dif[v].sum() for v in groups.values()])
        bootstrap[metric]=dict(difference=float(dif.mean()),molecule95=np.quantile(dif[ix].mean(1),[.025,.975]).tolist(),
            scaffold95=np.quantile(sums[gix].sum(1)/counts[gix].sum(1),[.025,.975]).tolist())
    return dict(n=n,new=new,other=other,corrected=good,damaged=bad,changed=different,net_top1=len(good)-len(bad),scaffolds=len(groups),bootstrap=bootstrap)
comparators=['original_R13_8601','original_R13_8602','original_R13_8603','original_consensus','original_coverage','expanded_coverage','expanded_consensus']
subsets={'common':[r for r in rows if not r['rare']],'rare':[r for r in rows if r['rare']]}
subsets.update({'element_'+el:[r for r in rows if el in r['elements']] for el in sorted(TARGET)})
subsets.update({'novelty_'+x:[r for r in rows if r['novelty']==x] for x in sorted({r['novelty'] for r in rows})})
subsets.update({'source_'+x:[r for r in rows if r['source']==x] for x in sorted({r['source'] for r in rows})})
subsets.update({'confidence_'+x:[r for r in rows if r['choice']['confidence']==x] for x in ('alta','media','baja')})
subsets.update({'abstain':[r for r in rows if r['choice']['abstain']],'non_abstain':[r for r in rows if not r['choice']['abstain']],
    'changed_vs_primary':[r for r in rows if r['changed_vs_primary']],'unchanged_vs_primary':[r for r in rows if not r['changed_vs_primary']],
    'same_formula_multiple':[r for r in rows if r['retrieval']['R4']['same_formula']>1],
    'retrieved_original':[r for r in rows if r['retrieval']['R0']['retrieved']],
    'recovered_by_expansion':[r for r in rows if not r['retrieval']['R0']['retrieved'] and r['retrieval']['R4']['retrieved']]})
summaries={name:metrics(rs) for name,rs in subsets.items() if rs}
retrieval_summary={name:dict(n=200,retrieved=sum(r['retrieval'][name]['retrieved'] for r in rows),mean_candidates=float(np.mean([r['retrieval'][name]['candidates'] for r in rows])),
    empty_queries=sum(r['retrieval'][name]['candidates']==0 for r in rows),truncated_queries=sum(r['retrieval'][name]['truncated']>0 for r in rows)) for name in ('R0','R4')}
out=dict(status='COMPLETE_FROZEN_INDIVIDUAL_EVALUATION',utc=datetime.now(timezone.utc).isoformat(),experiment='R20',n=200,spectra=481,
    metrics=metrics(rows),comparisons={c:compare(rows,c) for c in comparators},subgroup_metrics=summaries,
    subgroup_comparisons={g:{c:compare(subsets[g],c) for c in ('original_R13_8601','original_coverage')} for g in ('common','rare','novelty_strict','novelty_diagnostic_new_identity') if subsets.get(g)},
    retrieval=retrieval_summary,recovered=[r['case_id'] for r in subsets['recovered_by_expansion']],missing=[r['case_id'] for r in rows if not r['retrieval']['R4']['retrieved']],
    sampling=read(HERE/'sealed/sampling_summary.json'),normalization=dict(rdkit=rdBase.rdkitVersion,candidate_checks=len(unique_smiles),answer_checks=200,no_equivalent_duplicates=True),
    reviewed_candidate_counts=dict(mean=float(np.mean([r['choice']['shown_candidate_count'] for r in rows])),max=max(r['choice']['shown_candidate_count'] for r in rows)),
    interpretation=['Individual top1 and explicit alternatives were authored before answers; the remaining list up to25 is automatic.',
        'Primary comparator original frozen R13seed8601 was selected before labels; other baselines are diagnostics.',
        'All200 cases including empty/missing pools and abstentions count in the primary score.',
        'Common/rare enrichment140/60 is not Kaggle prevalence; rare here means P/B/Si/Se/I.',
        '193 strict novelty cases and7 identity-new B/Si diagnostics must be distinguished.',
        'Known catalogue retrieval, possible previous candidate-negative exposure; no de-novo structure generation.',
        'Procedural blinding in one assistant workspace, not an independent external study.',
        'Confidence is qualitative; correct identity does not prove the proposed fragmentation mechanism.',
        'Not full MIDX0.479, hidden-test, leaderboard or medal evidence. No new model trained.'],cases=rows)
save(HERE/'evaluation.json',out)
for rel,digest in freeze['hashes'].items():assert sha(HERE/rel)==digest,rel
state.update(status='EVALUATED_AWAITING_AUDIT',updated_utc=out['utc']);save(HERE/'state.json',state)
print(json.dumps({k:out[k] for k in ('status','n','metrics','comparisons','retrieval','recovered','missing','sampling')},ensure_ascii=False,indent=2))
print('Evaluation seconds',time.monotonic()-start,flush=True)
