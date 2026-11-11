"""Custodian prints aggregate availability only; no selected identities or answers."""
from common import *
cat,props,pool,old=eligible();groups={
    'new_identity':pool,
    'new_formula_scaffold_vs_R19':[r for r in pool if r['post_R19_formula_new'] and r['post_R19_scaffold_new']],
    'historically_strict_plus_R19':[r for r in pool if r['novelty']=='strict' and r['post_R19_formula_new'] and r['post_R19_scaffold_new']]}
result={g:dict(total=len(rs),rare=sum(r['rare'] for r in rs),common=sum(not r['rare'] for r in rs),elements={e:sum(e in elements(props[r['key']]['formula']) for r in rs) for e in sorted(TARGET)}) for g,rs in groups.items()}
save(HERE/'survey.json',dict(status='PASS',counts=result,labels_exposed=False,R19_all300_excluded=True,queries_selected=False));print(json.dumps(result,indent=2))
