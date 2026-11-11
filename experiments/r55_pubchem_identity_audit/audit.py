"""Independent loop-based membership/ppm replay; oracle diagnostics only."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import sys,math
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/r49_tims_public_reliability'))
from r49_common import read,save,sha,utc,loadz,disk
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import metric_key
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
for p,h in read(HERE/'LOCAL_EVALUATION_FREEZE.json')['files'].items():assert sha(ROOT/p)==h,p
f=pd.read_parquet(HERE/'per_query.parquet');cat=pd.read_parquet(HERE/'oracle_diagnostic/canonical_matches_NOT_CANDIDATES.parquet')
queries=read(ROOT/'experiments/r54_pubchem_open_windows/queries.json');r=read(HERE/'RESULTS.json')
bykey={k:list(g.itertuples()) for k,g in cat.groupby('metric_key')}
for q,row in enumerate(f.itertuples()):
    query=queries[q];assert query['molecule_id']==row.molecule_id
    group=bykey.get(row.key,[]);assert row.verified_catalogue==bool(group)
    physical=False;supported=False;source_hit=False
    for candidate in group:
        s=min(abs(candidate.mass-m)/p*1e6 for m,p in zip(query['neutral'],query['precursor']))
        a=min(abs(candidate.computed_mass-m)/p*1e6 for m,p in zip(query['neutral'],query['precursor']))
        source_hit=source_hit or s<=20
        physical=physical or (s<=20 and a<=20)
        supported=supported or (s<=20 and a<=20 and candidate.supported)
    assert row.source_window==source_hit and row.physical_window==physical and row.supported_window==supported
for i in np.linspace(0,len(cat)-1,min(48,len(cat)),dtype=int):
    row=cat.iloc[i];assert metric_key(row.smiles)==row.metric_key
assert r['missing_expanded_context']['queries']==133
assert r['missing_expanded_context']['verified_supported_window']==int(f.loc[f.expanded_pool_rank==0,'supported_window'].sum())
save(HERE/'COMPLETED_REVIEW.json',dict(status='PASS',utc=utc(),replayed_queries=len(f),canonical_keys_rechecked=min(48,len(cat)),
    results_sha256=sha(HERE/'RESULTS.json'),per_query_sha256=sha(HERE/'per_query.parquet'),free_disk_gib=disk(),answer_aware_oracle=True,not_predictions=True))
save(HERE/'state.json',dict(experiment='R55',stage='COMPLETE_AUDITED_DIAGNOSTIC',active_process=False,updated_utc=utc(),scientific_status=r['status'],
    kernel_ref='jarturo/casmi26-r55-pubchem-identity-audit',version=1,remote_status='COMPLETE'))
path=ROOT/'experiments/research_cycle_20261104.json';c=read(path)
c.update(current_experiment='R55',active_state='experiments/r55_pubchem_identity_audit/state.json',active_process=False,updated_utc=utc(),
    next_action='R56_PUBLIC_FINGERPRINT_CONTRACT_AUDIT_BEFORE_QUERY_ONLY_OPEN_RETRIEVAL' if r['proceed_to_query_only_test'] else 'REVIEW_CATALOGUE_GAPS_AND_INDEX_ALIASES_BEFORE_NEW_TRAINING')
for x in c['experiments']:
    if x['id']=='R55':x.update(stage='COMPLETE_AUDITED_DIAGNOSTIC',scientific_status=r['status'])
save(path,c)
with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as log:
    log.write('\n\n'+utc()+' R55 '+r['status']+';ANSWER-AWAREoraclecatalogueaudit,NOTpredictions. Additionalverifiedsupportedanswersamong133missingcontext='+str(r['missing_expanded_context']['verified_supported_window'])+'. Audit512memberships/48canonicalkeysPASS. NoGPU/submission/reserve;neverreuseanswer-selectedcandidateexport.\n')
print('R55 audit PASS; answer-aware diagnostic only, not a predictive success.')
