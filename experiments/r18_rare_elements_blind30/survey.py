"""Aggregate counts only; no labels or case identities are printed."""
import time
from common import *
start=time.monotonic();mol,props,available,inputs,raw_counts,exkeys,exformula,exscaf=build_inventory()
counts={}
for tier in ('strict','new_formula','new_identity'):
    rows=[r for r in available if r['novelty']==tier]
    counts[tier]={el:len({r['key'] for r in rows if el in r['target_elements']}) for el in TARGET}
    counts[tier]['distinct_identities']=len({r['key'] for r in rows})
report=dict(status='SURVEY_ONLY',rows_read_without_identity_output=True,raw_new_identity_element_counts={k:len(v) for k,v in sorted(raw_counts.items())},
    eligible_counts_by_disjoint_novelty_tier=counts,distinct_eligible_identities=len({r['key'] for r in available}),
    excluded_keys=len(exkeys),excluded_formulas=len(exformula),excluded_scaffolds=len(exscaf),seconds=time.monotonic()-start,
    note='Counts overlap across elements if a molecule has several targets; tiers are disjoint. No spectra interpreted or ranking labels exposed.')
save(HERE/'survey.json',report);print(json.dumps(report,ensure_ascii=False,indent=2))
