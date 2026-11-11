"""Post-label descriptive error analysis. Does not change any ranking or score."""
from common import *
E=read(HERE/'evaluation.json');A=read(HERE/'automatic_rankings.json');public=read(HERE/'public_rows_post_unblind.json')
outcomes=[];not_any_leader=[];origins=collections.defaultdict(list);failures=[]
for r in E['cases']:
    mid=r['case_id'];d=read(HERE/'dossiers'/f'{mid}.json');p=r['choice'];cid=p['prefix'][0] if p['prefix'] else None
    c=next((c for c in d['candidates'] if c['candidate_id']==cid),{})
    good=r['methods']['individual_mixed25']['top1'];origins[r['selected_origin'] or 'empty'].append(good)
    rec=dict(case_id=mid,confidence=p['confidence'],correct=good,rank=r['methods']['individual_mixed25']['rank'],chosen=cid,chosen_formula=c.get('formula'),
        true_formula=r['formula'],true_ids=r['true_candidate_ids'],source=r['source'],origin=r['selected_origin'],same_formula=c.get('formula')==r['formula'],
        true_mass_errors=r['true_precursor_errors'],same_formula_candidates=r['retrieval']['R4']['same_formula'],
        acquisition=[dict(adduct=v['adduct'],precursor_mz=v['precursor_mz']) for v in d['raw_views']])
    outcomes.append(rec)
    if not good:failures.append(rec)
    if cid and cid not in {v[0] for v in A[mid].values() if v}:not_any_leader.append(rec)
missing=[r for r in failures if not r['true_ids']];ranking=[r for r in failures if r['true_ids']]
result=dict(label='POSTHOC_DESCRIPTION_NOT_NEW_CONFIRMATION',total_cases=200,incorrect=30,retrieval_failures=len(missing),ranking_failures=len(ranking),
    ranking_errors_same_formula=sum(r['same_formula'] for r in ranking),ranking_errors_different_formula=sum(not r['same_formula'] for r in ranking),
    origin_counts={k:dict(n=len(v),correct=sum(v),incorrect=len(v)-sum(v)) for k,v in origins.items()},
    manual_choice_not_winner_of_any_automatic_method=not_any_leader,failures=failures,
    recovered_correct=[r['case_id'] for r in outcomes if r['case_id'] in E['recovered'] and r['correct']],
    existing_pool_corrected=[m for m in E['comparisons']['original_R13_8601']['corrected'] if m not in E['recovered']],
    high_confidence_errors=[r for r in failures if r['confidence']=='alta'],all_outcomes=outcomes)
save(HERE/'diagnosis.json',result)
print(json.dumps({k:v for k,v in result.items() if k not in ('all_outcomes','failures')},ensure_ascii=True,indent=2))
print('COMPACT ERRORS')
for r in failures:print(r['case_id'],r['confidence'],'rank',r['rank'],'chosen',r['chosen_formula'],'truth',r['true_formula'],'origin',r['origin'],'directppm',round(r['true_mass_errors']['best_view_ppm'],2))
print('PUBLIC MISSING ROWS')
for m in ('X029','X053','X093','X105','X114','X184'):
    print(m,json.dumps([{k:v for k,v in x['values'].items() if not isinstance(v,list)} for x in public[m]],ensure_ascii=True))
