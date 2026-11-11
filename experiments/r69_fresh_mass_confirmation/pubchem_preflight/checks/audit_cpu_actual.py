"""Read-only review of the finished R69 CPU job, without answers or predictions.

Writes a separate review only. Never rewrites the frozen report/kernel/diagnostic.
The tiny synthetic masking test loads no real identity mask or model.
"""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import ast,collections,hashlib,importlib.util,json,math,sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
sys.dont_write_bytecode=True;pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;PREFLIGHT=HERE.parent;R69=PREFLIGHT.parent;ROOT=R69.parents[1]
EXPECTED_REPORT='3f29cddeccb2d38649f2be235abd732ba7e12ba52e42a5457020a36b4bbb0d2a'
EXPECTED_KERNEL='c2544d9c50720ca9fd8530453ae889e7d827a980bc095dda4961e88e87d0374e'
EXPECTED_DIAGNOSTIC='e08e842b7f66d976fde524c41f8df619f9fbcbf1bbab8b949bfc2ac0809ca70e'
EXPECTED_POLICY='40bb88d743a28bc220ddb6a0e7e70a300c69fd16b9affb8afa26c5d675d4610a'

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m

report_path=PREFLIGHT/'output_v1/r69_pubchem_preflight.json'
completion_path=PREFLIGHT/'output_v1/r69_cpu_complete.json'
report=read(report_path);completion=read(completion_path)
build=read(PREFLIGHT/'revisions/v2/BUILD.json');payload=R69/'upload'
kernel_path=PREFLIGHT/'revisions/v2/launch/kernel.py'
assert sha(report_path)==EXPECTED_REPORT==completion['report_sha256']
assert sha(kernel_path)==EXPECTED_KERNEL==completion['kernel_sha256']==build['kernel_sha256']
assert completion['source_sha256']==build['source_sha256']
assert report['diagnostic_script_sha256']==EXPECTED_DIAGNOSTIC==build['source_sha256']['diagnostic.py']
assert build['source_sha256']['pubchem_mask.py']==EXPECTED_POLICY
assert completion['protocol']=='R69_CPU_PREFLIGHT_WRAPPER_V1' and completion['status']=='COMPLETE_VALIDATED'
assert completion['completed_windows']==40
assert completion['payload_manifest_sha256']==sha(payload/'launch_manifest.json')==build['dataset_manifest_sha256']
assert completion['parser_defer_parity_receipt_sha256']==build['source_sha256']['parser_defer_parity_receipt.json']
assert report['protocol']=='R69_REAL_CATALOGUE_PREFLIGHT_V1' and report['status']=='COMPLETE_CPU_DIAGNOSIS'
assert report['validation_gate_passed'] is True and report['completed_windows']==report['expected_windows']==40
assert report['remaining_indices']==[] and report['error'] is None
assert report['current_run_partial_rows']==0 and not report['budget_exhausted'] and not report['controlled_budget_stop']
assert report['arrow_cpu_threads']==report['arrow_io_threads']==1 and report['rdkit']=='2026.03.3'
for flag in ('answers_loaded','query_truth_mapping_loaded','models_loaded','gpu_used','predictions_generated','submission','scientific_policy_changed'):
    assert report[flag] is False
for flag in ('gpu_used','models_loaded','answers_loaded','submission'):assert completion[flag] is False
required_faults={'parser_valid_unkeyable','unhandled_unkeyable','coercion_fault','identity_disagreement'}
assert set(report['scientific_policy_faults'])==required_faults
assert all(v==0 for v in report['scientific_policy_faults'].values())
binding=report['bindings']
assert binding['payload_manifest_sha256']==sha(payload/'launch_manifest.json')
for name,value in binding['input_sha256'].items():assert sha(payload/name)==value,name
assert binding['production_policy_sha256']==EXPECTED_POLICY
assert binding['main_pool_sha256']==report['main_pool']['sha256']

# Verify exact executable sources embedded in the immutable launched kernel.
literals={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(kernel_path.read_text()).body[:3]}
sources=literals['SOURCES']
for name,source in sources.items():assert hashlib.sha256(source.encode()).hexdigest()==build['source_sha256'][name]
parity=json.loads(sources['parser_defer_parity_receipt.json'])
assert parity['status']=='PASS_EXACT_PUBLIC_PROBE_PARITY' and parity['cases']==44
assert parity['pubchem_mask_sha256']==EXPECTED_POLICY and parity['rdkit']=='2026.03.3'
diag_ast=ast.parse(sources['diagnostic.py'])
main=next(n for n in diag_ast.body if isinstance(n,ast.FunctionDef) and n.name=='main')
explicit_calls=[n for n in ast.walk(main) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
  and isinstance(n.func.value,ast.Name) and n.func.value.id=='policy'
  and n.func.attr in ('filter_bundle','pool_reference_indices')]
assert len(explicit_calls)==2
for call in explicit_calls:
    assert any(k.arg=='mask' and isinstance(k.value,ast.Name) and k.value.id=='mask' for k in call.keywords)
    assert any(k.arg=='sink' for k in call.keywords)
constructors=[n for n in ast.walk(main) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='mask' for t in n.targets)]
assert len(constructors)==1 and ast.unparse(constructors[0].value)=='masks.RetrievalMask(payload)'
policy_ast=ast.parse(sources['pubchem_mask.py'])
record=next(n for n in policy_ast.body if isinstance(n,ast.FunctionDef) and n.name=='_record')
assert any(isinstance(n,ast.Name) and n.id=='_MASK' for n in ast.walk(record))
assert 'mask' not in [a.arg for a in record.args.args+record.args.kwonlyargs]
assert not any(isinstance(n,ast.Attribute) and n.attr=='_MASK' for n in ast.walk(diag_ast))

# Exact query-only masses/order, no answers or label joins.
chem_path=ROOT/'research/r67_class3_generation_audit/public_source/casmi26-v3-models/code/casmi/chem.py'
assert sha(chem_path)==binding['source_pins']['chem']
chem=load('r69_actual_audit_chem',chem_path)
query=pq.read_table(payload/'queries.parquet',columns=['molecule_id','precursor_mz','adduct'],use_threads=False).to_pandas()
assert len(query)==137
query['nm']=chem.neutral_mass(query.precursor_mz.values.astype(np.float64),query.adduct.values)
groups=list(query.groupby('molecule_id',sort=False));assert len(groups)==40
totals=collections.Counter();null_receipts=0;pool_removed=0;pool_windows=0;invalid_hashes=set()

def check_receipt(x):
    global null_receipts
    assert x['protocol']=='R68_RETRIEVAL_MASK_V1'
    assert x['remaining_forbidden']==0 and x['query_mapping_loaded'] is False
    assert x['rows_before']==x['removed']+x['rows_after']
    assert all(isinstance(x[k],int) and x[k]>=0 for k in ('rows_before','removed','rows_after'))
    # An exception is allowed only for the exact observed null/null logging defect.
    assert x['mask_sha256'] is None and x['lookup_sha256'] is None
    null_receipts+=1

assert len(report['windows'])==40 and [w['query_index'] for w in report['windows']]==list(range(40))
for qi,w in enumerate(report['windows']):
    mid,sub=groups[qi];target=float(np.median(sub.nm.values[np.isfinite(sub.nm.values)]))
    assert w['query_id']==str(mid) and w['target_mass_hex']==target.hex()==float(w['target_mass']).hex()
    assert w['production_filter_checked'] is True
    c=w['counts'];r=w['production_filter_receipt'];check_receipt(r);totals.update(c)
    assert all(c.get(k,0)==0 for k in required_faults)
    assert [s['store'] for s in w['stores']]==['tier','delta_pc','growth_pc']
    assert c['rows']==sum(s['rows'] for s in w['stores'])==r['rows_before']
    assert c['withdrawn_rows']==r['removed']
    assert c['parser_invalid_deferred']==r['parser_invalid_deferred']==len(r['parser_invalid_records'])
    assert c['parser_invalid_deferred']==c['public_parser_would_reject']==c['public_score_key_would_reject']==c['metric_key_none']==c['mask_unkeyable_assertion']==c['anomaly']
    assert r['stage']=='pubchem_before_pass1' and r['before_selection'] is True
    assert r['parser_invalid_policy']=='preserve_row_and_prior_for_original_rejection'
    assert r['parser_valid_unkeyable_policy']=='fail_closed'
    assert r['aligned_prior_names']==w['aligned_prior_names']==sorted(w['prior_shapes'])
    assert all(shape==[c['rows']] for shape in w['prior_shapes'].values())
    for s in w['stores']:
        assert s['end']-s['start']==s['rows']>=0
        assert len(s['window_mass_offsets_smiles_sha256'])==64 and s['prior_window_sha256']
        assert all(len(h)==64 for h in s['prior_window_sha256'].values())
    seen=set()
    for item in r['parser_invalid_records']:
        assert item['reason']=='official_parser_rejects' and item['action']=='deferred_to_original_ok_false_gate'
        assert 0<=item['window_row']<c['rows'] and item['window_row'] not in seen
        seen.add(item['window_row']);assert len(item['smiles_sha256'])==64;invalid_hashes.add(item['smiles_sha256'])
    pool=w['main_pool'];assert pool['production_filter_checked'] is True
    assert len(pool['receipts'])==len(pool['windows']) in (1,2)
    assert pool['receipts'][0]['ppm']==10.
    if len(pool['receipts'])==2:assert pool['receipts'][0]['rows_after']==0 and pool['receipts'][1]['ppm']==30.
    for pr,ps in zip(pool['receipts'],pool['windows']):
        check_receipt(pr);pool_removed+=pr['removed'];pool_windows+=1
        assert pr['stage']=='pubchem_best_pool_fz_before_max' and pr['preserve_original_indices'] is True
        assert pr['rows_before']==ps['rows']==ps['end']-ps['start'] and pr['ppm']==ps['ppm']
        assert len(ps['window_sha256'])==64
    assert pool['retained_rows']==pool['receipts'][-1]['rows_after']
assert dict(totals)==report['cumulative_complete_window_totals']
assert totals['rows']==report['current_run_rows_inspected']==report['current_run_committed_rows']
assert report['current_run_completed_indices']==list(range(40))
assert null_receipts==80 and pool_windows==40

# Reproduce logging defect with the exact frozen policy and an invented tiny mask.
# Set only the module's ephemeral global in this process; no source/data file changes.
policy_path=ROOT/'experiments/r68_full_mass_repair/pubchem_mask.py';assert sha(policy_path)==EXPECTED_POLICY
policy=load('r69_actual_audit_policy',policy_path)
class TinyMask:
    report={'mask_sha256':'fixture-mask','lookup_sha256':'fixture-lookup'}
    def forbidden(self,s,raw_key=''):return s=='CCN'
tiny=TinyMask();smiles=['CCO','CCN','CCC'];priors={'ls':np.array([1.,99.,3.],dtype=np.float32)}
first=[];policy._MASK=None
out0,prior0=policy.filter_bundle(smiles,priors,mask=tiny,sink=first.append)
second=[];policy._MASK=tiny
out1,prior1=policy.filter_bundle(smiles,priors,mask=tiny,sink=second.append)
assert out0==out1==['CCO','CCC'] and prior0['ls'].tobytes()==prior1['ls'].tobytes()
assert first[0]['removed']==second[0]['removed']==1
assert first[0]['mask_sha256'] is first[0]['lookup_sha256'] is None
assert second[0]['mask_sha256']=='fixture-mask' and second[0]['lookup_sha256']=='fixture-lookup'
for key in first[0]:
    if key not in ('mask_sha256','lookup_sha256'):assert first[0][key]==second[0][key]

audit=dict(status='PASS_REAL40_WITH_EXACT_NULL_RECEIPT_PROVENANCE_EXCEPTION',
  report_sha256=sha(report_path),completion_sha256=sha(completion_path),kernel_sha256=sha(kernel_path),
  diagnostic_sha256=EXPECTED_DIAGNOSTIC,production_policy_sha256=EXPECTED_POLICY,
  payload_manifest_sha256=sha(payload/'launch_manifest.json'),input_sha256=binding['input_sha256'],
  completed_windows=40,spectra=137,catalogue_rows=totals['rows'],
  distinct_input_smiles_reported=report['unique_input_smiles_inspected_this_run'],
  pubchem_withdrawn_rows=totals['withdrawn_rows'],main_pool_withdrawn_rows=pool_removed,
  parser_invalid_deferred_rows=totals['parser_invalid_deferred'],parser_invalid_distinct_hashes=len(invalid_hashes),
  parser_valid_unkeyable=0,coercion_faults=0,identity_disagreements=0,
  receipt_count=80,null_null_receipt_count=80,main_pool10ppm_windows=40,main_pool30ppm_windows=0,
  exact_query_mass_and_order_recomputed=True,all_granular_counts_consistent=True,
  source_chain_verified=True,tiny_exact_policy_reproduced_logging_defect=True,
  tiny_numerical_and_order_outputs_identical_with_and_without_global_binding=True,
  provenance_origin='inherited_pinned_top_level_input_binding; per-window fields remain null',
  recommendation='accept only exact pinned CPU report/source job with null/null receipt exemption; no numerical rerun required',
  reject_conditions=['different report/kernel/diagnostic/policy/input bindings','non-null wrong hash',
    'one null and one non-null hash','missing granular checks','any scientific policy fault','incomplete job'],
  scientific_policy_changed=False,reports_or_sources_modified=False,answers_loaded=False,
  predictions_loaded=False,gpu_used=False,network_used=False,remote_actions_performed=False,
  limits=['Public full catalogue buffers are not mounted locally; this reviews frozen executed-source receipts and recomputes only query masses.',
    'Raw candidate anomaly JSONL was not downloaded; 24 parser-rejected rows are checked through source-guarded receipts and hashes, not reparsed here.',
    'This CPU input audit does not validate predictions or establish submission eligibility.'],
  elapsed_diagnostic_seconds=report['elapsed_seconds'],audit_script_sha256=sha(__file__))
(HERE/'CPU_ACTUAL_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:audit[k] for k in ('status','completed_windows','catalogue_rows','pubchem_withdrawn_rows',
  'main_pool_withdrawn_rows','parser_invalid_deferred_rows','receipt_count','null_null_receipt_count','report_sha256')}))
