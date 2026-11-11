"""Custodian audit: output aggregate provenance only, never query answers/scores."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
import collections
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
V1=ROOT/'experiments/r21_signal_confirmation_gpu';V2=ROOT/'experiments/r21_signal_confirmation_gpu_v2'
pa.set_cpu_count(1);pa.set_io_thread_count(1);sys.dont_write_bytecode=True
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def walk(x,keys,scaffolds,formulas):
    if isinstance(x,list):
        for v in x:walk(v,keys,scaffolds,formulas)
    elif isinstance(x,dict):
        for k in ('key','metric_key','inchikey14'):
            if isinstance(x.get(k),str):keys.add(x[k])
        if isinstance(x.get('scaffold'),str):scaffolds.add(x['scaffold'])
        if isinstance(x.get('formula'),str):formulas.add(x['formula'])
        for v in x.values():
            if isinstance(v,(list,dict)):walk(v,keys,scaffolds,formulas)

old=read(V1/'survey.json');new=read(V2/'survey.json')
p1=read(V1/'sealed/external_reservoir.json');p2=read(V2/'sealed/external_reservoir.json')
assert sha(V1/'sealed/external_reservoir.json')==old['reservoir_sha256']
assert sha(V2/'sealed/external_reservoir.json')==new['reservoir_sha256']
keys=set();scaf=set();formula=set();checked={}
for rel,digest in (old['exclusion_pins'] | new['exclusion_pins']).items():
    path=ROOT/rel;assert sha(path)==digest,rel;walk(read(path),keys,scaf,formula);checked[rel]=digest
reconstructed={k:copy.deepcopy(v) for k,v in p1.items() if k not in keys}
for values in reconstructed.values():
    for v in values:
        v['properties']['scaffold_new']=v['properties']['scaffold'] not in scaf
        v['properties']['formula_new']=v['properties']['formula'] not in formula
recount=dict(identity_new=len(p2),scaffold_new=sum(v[0]['properties']['scaffold_new'] for v in p2.values()),
             formula_and_scaffold_new=sum(v[0]['properties']['scaffold_new'] and v[0]['properties']['formula_new'] for v in p2.values()),
             new_scaffold_groups=len({v[0]['properties']['scaffold'] for v in p2.values() if v[0]['properties']['scaffold_new']}),
             prior_query_keys=len(keys))
diff_fields=collections.Counter();changed_records=0
for k in set(p2)&set(reconstructed):
    for a,b in zip(p2[k],reconstructed[k]):
        for field in set(a['properties'])|set(b['properties']):
            if a['properties'].get(field)!=b['properties'].get(field):diff_fields[field]+=1
        if a!=b:changed_records+=1
selection=read(V2/'sealed/all_labels.json')
assert len(selection)==480
assert set(p2)==set(reconstructed), 'Reservoir identities differ'
selection_flags={field:sum(r[field] != (r['scaffold'] not in scaf if field=='scaffold_new' else r['formula'] not in formula) for r in selection)
                 for field in ('scaffold_new','formula_new')}
report=dict(status='AGGREGATE_RECOUNT',original_v1_counts={k:old[k] for k in recount},stored_v2_counts={k:new[k] for k in recount},
            recounted_v2_counts=recount,stale_fields={k:dict(stored=new[k],recounted=v) for k,v in recount.items() if new[k]!=v},
            reservoir_identity_set_reproduces=True,removed_v1_identities=len(p1)-len(p2),
            reservoir_full_object_reproduces=p2==reconstructed,changed_records=changed_records,property_differences=dict(diff_fields),
            selected_queries=480,selected_overlap_with_pinned_history=sum(r['key'] in keys for r in selection),
            selected_novelty_flag_errors=selection_flags,query_answers_or_predictions_exported=False,
            provenance_hashes={'v1_reservoir':old['reservoir_sha256'],'v2_reservoir':new['reservoir_sha256'],
                               'panel':sha(V2/'upload/panel_manifest.json'),'code':sha(Path(__file__))},
            exclusions_checked=len(checked))
(HERE/'r21_selection_recount.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

# Re-run the original split auditor, redirecting its report to this audit directory.
# Its custodian accesses sealed metadata programmatically; none is printed/exported.
sys.path.insert(0,str(V2))
spec=importlib.util.spec_from_file_location('r21_input_audit_external_review',V2/'audit_inputs.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.save=lambda path,data:(HERE/'r21_input_gate_rechecked.json').write_text(json.dumps(data,indent=2))
module.main()

# Cheap feasibility of the proposed >=50 NP validation intersection.
neur=pq.read_table(ROOT/'experiments/r10_r8_confirmation_0479_gpu/cache/public_neural/molecules.parquet',use_threads=False).to_pandas()
look=pq.read_table(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',columns=['normalized_smiles','metric_key'],use_threads=False).to_pandas()
npdata=pq.read_table(ROOT/'data/train.parquet',columns=['normalized_smiles','ingest_lib'],
                     filters=[('ingest_lib','==','enveda-np-examples')],use_threads=False).to_pandas().drop_duplicates('normalized_smiles')
key_of=dict(zip(look.normalized_smiles,look.metric_key));npkeys={key_of[s] for s in npdata.normalized_smiles}
held=set(neur.loc[neur.split.eq('validation'),'key']);seen=set(neur.key)
feasible=dict(np_metric_identities=len(npkeys),np_in_neural_roster=len(npkeys&seen),
              np_in_sanpier_validation=len(npkeys&held),required_np_intersection=50,
              maximum_after_any_additional_fold_intersection=len(npkeys&held),
              meets_proposed_minimum_before_fold_check=len(npkeys&held)>=50,
              training_code_available=True,split_roster_available=True,
              no_gpu_needed_to_establish_cardinality=True,
              note='Best validation checkpoint can avoid direct gradient training on these identities; final refit cannot. Other base engines need their own exposure audit.')
(HERE/'proposed_panel_feasibility.json').write_text(json.dumps(feasible,indent=2));print('PANEL FEASIBILITY',json.dumps(feasible),flush=True)
