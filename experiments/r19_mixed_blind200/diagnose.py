"""Descriptive error attribution AFTER confirmation; no new rankings or tuning."""
from common import *
from datetime import datetime,timezone
e=read(HERE/'evaluation.json');ret=read(HERE/'retrieval.json');byid={r['query_id']:r for r in e['cases']};cat=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');bykey={m['key']:m for m in cat}
report=dict(utc=datetime.now(timezone.utc).isoformat(),posthoc=True,new_predictions=False,comparisons={})
for name in ('retrieval_physical','signal_same_pool','combined_neural'):
    comp=e['comparisons'][name];out={}
    for kind in ('corrected','damaged'):
        records=[]
        for mid in comp[kind]:
            r=byid[mid];winning=r['methods'][comp['new']]['prediction'];candidate=next(c for c in ret[mid]['policies'][e['selected_policy']]['candidates'] if c['smiles']==winning);m=cat[candidate['index']]
            records.append(dict(query_id=mid,group='rare' if r['rare'] else 'common',elements=r['elements'],winner_origin=candidate['origin'],winner_formula=m['formula'],true_formula=r['formula'],same_formula=m['formula']==r['formula'],old_rank=r['methods'][comp['old']]['rank'],new_rank=r['methods'][comp['new']]['rank']))
        out[kind]=records;out[kind+'_winner_origins']=dict(collections.Counter(r['winner_origin'] for r in records))
    report['comparisons'][name]=out
report['missing']=[dict(query_id=r['query_id'],formula=r['formula'],elements=r['elements'],source=r['source'],reason=r['expanded_retrieval_status'],errors=r['true_precursor_errors'],counts=r['retrieval'][e['selected_policy']]) for r in e['cases'] if r['query_id'] in e['missing']]
report['recovered']=[dict(query_id=r['query_id'],elements=r['elements'],formula=r['formula'],origin=r['retrieval'][e['selected_policy']]['true_origin'],errors=r['true_precursor_errors'],coverage_rank=r['methods']['expanded_coverage']['rank'],neural_rank=r['methods']['expanded_fused_8601']['rank']) for r in e['cases'] if r['query_id'] in e['recovered']]
report['warning']='Mechanism attribution is descriptive; water-loss compatibility is not proof of a real precursor loss. Do not pick a new policy/weight on these200 labels.'
save(HERE/'diagnosis.json',report);print(json.dumps({k:v for k,v in report.items() if k!='comparisons'},indent=2))
