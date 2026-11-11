from common import *
start=time.monotonic();cat,props,available,audit=inventory()
assert not (HERE/'sealed/reservoir.json').exists(),'Do not overwrite reservoir'
save(HERE/'sealed/reservoir.json',available)
counts={split:{str(rare):sum(r['split']==split and r['rare']==rare for r in available) for rare in (False,True)} for split in ('development','confirmation')}
byel={split:{el:sum(r['split']==split and el in elements(props[r['key']]['formula']) for r in available) for el in sorted(TARGET)} for split in counts}
out=dict(audit,split_group_counts=counts,rare_elements=byel,novelty_counts=dict(collections.Counter(r['novelty'] for r in available)),seconds=time.monotonic()-start,
    reservoir_sha256=sha(HERE/'sealed/reservoir.json'),note='Aggregate survey only. No individual identities or group-to-query mappings exposed. No filtering by retrieval hit or model predictions.')
save(HERE/'survey.json',out)
print(json.dumps({k:v for k,v in out.items() if k!='exclusion_pins'},ensure_ascii=False,indent=2))
