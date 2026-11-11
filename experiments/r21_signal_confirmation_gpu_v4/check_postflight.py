"""Regression of the actual v3 failure on 480 saved outputs, without answers/GPU."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
import ast, base64, contextlib, copy, hashlib, io, json, shutil, sys, time, traceback
from pathlib import Path
import pandas as pd
import pyarrow
pyarrow.set_cpu_count(1);pyarrow.set_io_thread_count(1)
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
V2=HERE.parent/'r21_signal_confirmation_gpu_v2'
V3=HERE.parent/'r21_signal_confirmation_gpu_v3'
sys.path.insert(0,str(HERE/'upload'))
import recovery as rec
rec.ROOT=HERE/'upload/recovery_cache'
WORK=HERE/'checks/postflight';WORK.mkdir(parents=True,exist_ok=True)
os.chdir(WORK)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name in ('submission.csv','baseline_submission.csv','submission_reference.csv','candidate_audit.json','experiment_audit.json'):
    shutil.copyfile(V3/'output'/name,WORK/name)
for stage in ('ice','gl'):
    dst=WORK/(stage+'_work');dst.mkdir(exist_ok=True)
    shutil.copyfile(rec.ROOT/(stage+'_work')/(stage+'_out.json.meta.json'),dst/(stage+'_out.json.meta.json'))
q=pd.read_parquet(V2/'upload/queries.parquet')
base=rec.read('recovery_base_engine1.json');eng=rec.read('eng_lists.json');pc=rec.read('pc_lists.json')
reference=pd.read_csv(WORK/'submission_reference.csv',dtype=str,keep_default_na=False)
# Postflight only serializes these three fields. They are structural fixtures
# made from real outputs, not a claim that the unknown intermediate maps replayed.
scope=dict(te=q,BASE=base,ENG=eng,PC=pc,n_err=0,IS_RERUN=True,SMOKE_N=12,T0=time.time(),
           E004_PREFLIGHT={'input_ids':sorted(base)},
           PREFUSION_LISTS={r.molecule_id:r.smiles.split(';') for r in reference.itertuples()},
           BASE_TAIL_CANDIDATES={k:list(v[0]) for k,v in base.items()},FUSION_OVERFLOW={})
nb=read(V2/'upload/public_0479.ipynb')
tree=ast.parse(''.join(nb['cells'][10]['source']))
x=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FROZEN_B64' for t in n.targets))
inner=json.loads(base64.b64decode(ast.literal_eval(x)))
original=''.join(inner['cells'][50]['source'])
try:
    exec(compile(original,'original_cell_50','exec'),dict(scope))
except AssertionError as e:
    location=[f for f in traceback.extract_tb(e.__traceback__) if f.filename=='original_cell_50'][-1]
    assert location.lineno==23, location
else:raise AssertionError('Original cell50 did not reproduce observed failure')
fixed=rec.patch_cell(50,original,{})
with contextlib.redirect_stdout(io.StringIO()):
    working=dict(scope);exec(compile(fixed,'repaired_cell_50','exec'),working)
report=read(WORK/'e004_verification.json');inputs=read(WORK/'e004_candidate_inputs.json')
assert report['processed_molecules']==report['output_rows']==480
assert report['engine2_nonempty']==len(inputs['engine2'])==479
assert report['placeholder_fill_rows']==report['base_errors']==0
assert len(report['engine2_coverage']['expected_abstentions'])==1
assert read(WORK/'recovery_postflight_replay.json')['changed_rankings']==0
for name in ('prefusion','pubchem','base_tail','fusion_overflow'):assert len(inputs[name])==480
assert sha(WORK/'submission.csv')==sha(V3/'output/submission.csv')
negatives=[]
def reject(label, sc):
    try:
        with contextlib.redirect_stdout(io.StringIO()):exec(compile(fixed,'repaired_cell_50','exec'),sc)
    except AssertionError:negatives.append(label)
    else:raise AssertionError('Accepted invalid postflight: '+label)
bad=dict(scope);bad['ENG']=copy.deepcopy(eng);bad['ENG'].pop(next(iter(eng)))
reject('additional_missing_engine2_query',bad)
changed=pd.read_csv(WORK/'submission.csv',dtype=str,keep_default_na=False)
changed.loc[0,'smiles']='CCO';changed.to_csv(WORK/'submission.csv',index=False)
reject('changed_postflight_ranking',dict(scope))
shutil.copyfile(V3/'output/submission.csv',WORK/'submission.csv')
bad=dict(scope);bad['te']=q[q.molecule_id!=next(iter(base))]
reject('dropped_evaluation_query',bad)
# Re-check all remaining frozen code for unsafe direct global Engine2 accesses.
unsafe=[]
for i,c in enumerate(inner['cells']):
    if i<50 or c['cell_type']!='code':continue
    code=rec.patch_cell(i,''.join(c['source']),{})
    compile(code,f'cell_{i}','exec')
    for node in ast.walk(ast.parse(code)):
        if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Name) and node.value.id=='ENG':
            unsafe.append({'cell':i,'line':node.lineno})
assert not unsafe,unsafe
out=dict(status='PASS_ACTUAL_FAILURE_REGRESSION',original_failure_line=23,
         queries=480,engine2_lists=479,abstentions=1,removed_queries=0,changed_rankings=0,
         negative_controls_rejected=negatives,
         tested_original_and_repaired_cell50=True,
         later_consumer_cell52_missing_engine_branch='returns original ranking via ENG.get',
         later_consumer_cell54_coverage='counts ENG.get; no full coverage requirement',
         fixed_cell39_restore='query bytes and checkpoint SHA pinned; no downstream use of removed popularity-local variables',
         structural_fixture_fields=['PREFUSION_LISTS','BASE_TAIL_CANDIDATES','FUSION_OVERFLOW'],
         limits='CPU check tests serialization and guards; full scientific fusion replay is still required remotely at both boundaries.',
         labels_read=False,gpu_used=False,original_cell_sha256=hashlib.sha256(original.encode()).hexdigest(),
         patched_cell_sha256=hashlib.sha256(fixed.encode()).hexdigest())
(HERE/'postflight_regression.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
