"""Real-artifact replay contracts and failure injection before another GPU run."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
import ast
import base64
import copy
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
import pandas as pd
sys.dont_write_bytecode=True

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'r21_signal_confirmation_gpu_v2'
UP=HERE/'upload';WORK=HERE/'checks';WORK.mkdir(exist_ok=True)
sys.path.insert(0,str(UP));import recovery as rec
rec.ROOT=UP/'recovery_cache'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((UP/'recovery_manifest.json').read_text())
for rel,digest in manifest['files'].items():assert sha(UP/rel)==digest,rel
os.chdir(WORK)
rec.preflight(OLD/'upload')
q=pd.read_parquet(OLD/'upload/queries.parquet');eng=rec.read('eng_lists.json')
negative=[]
def reject(label,call):
    try:call()
    except (AssertionError,ValueError):negative.append(label)
    else:raise AssertionError('Negative control was accepted: '+label)
bad=copy.deepcopy(eng);bad.pop(next(iter(bad)))
reject('unexpected_missing_query',lambda:rec.validate_coverage(q,bad))
bad=copy.deepcopy(eng);bad[next(iter(bad))]['smiles']=[]
reject('empty_engine_prediction',lambda:rec.validate_coverage(q,bad))
badq=q.copy();badq.loc[badq.molecule_id=='Q21_faa846b7b1a395bd8874','precursor_mz']=200.
reject('query_mass_changed',lambda:rec.validate_coverage(badq,eng))
for stage in ('ice','gl'):
    items=rec.read(stage+'_work/'+stage+'_in.json')
    out=rec.restore_scores(stage,items,WORK/stage)
    assert out==rec.read(stage+'_work/'+stage+'_out.json')
    changed=copy.deepcopy(items);changed[0]['spectra'][0]['mz'][0]+=.001
    reject(stage+'_changed_peak',lambda:rec.restore_scores(stage,changed,WORK/stage))
    changed=copy.deepcopy(items);changed[0]['cands']=changed[0]['cands'][1:]
    reject(stage+'_changed_candidates',lambda:rec.restore_scores(stage,changed,WORK/stage))
items=rec.read('n1_work/n1_in.json');rec.restore_n1(items,WORK/'n1')
changed=copy.deepcopy(items);changed[0]['spectra'][0]['prec']+=.001
reject('n1_changed_precursor',lambda:rec.restore_n1(changed,WORK/'n1'))
for error in ('out of memory','smiles rejected unexpectedly','silent model failure'):
    reject('unknown_error_'+error,lambda:rec.check_meta({'status':'ok','errors':[error]}))
reject('prediction_failure',lambda:rec.check_meta({'status':'ok','n_pred_fail':1}))
reject('feature_failure',lambda:rec.check_meta({'status':'ok','n_feat_fail':1}))
reject('stage_error',lambda:rec.check_meta({'status':'error'}))

comp=WORK/'comp';comp.mkdir(exist_ok=True);shutil.copyfile(OLD/'upload/queries.parquet',comp/'test.parquet')
rec.channel('engine2',comp);rec.channel('pubchem',comp);rec.restore_base(comp)
before=pd.read_csv(rec.ROOT/'baseline_submission.csv',dtype=str,keep_default_na=False)
rec.assert_replay(before)
bad=before.copy();bad.loc[0,'smiles']='CCO'
reject('changed_partial_ranking',lambda:rec.assert_replay(bad))
reject('dropped_query',lambda:rec.assert_replay(before.iloc[:-1]))

nb=json.loads((OLD/'upload/public_0479.ipynb').read_text(encoding='utf-8'))
tree=ast.parse(''.join(nb['cells'][10]['source']))
value=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FROZEN_B64' for t in n.targets))
inner=json.loads(base64.b64decode(ast.literal_eval(value)))
patched={}
for i,c in enumerate(inner['cells']):
    if c['cell_type']!='code':continue
    original=''.join(c['source']);got=rec.patch_cell(i,original,{})
    compile(got,f'inner_cell_{i}','exec')
    if original!=got:patched[str(i)]=hashlib.sha256(got.encode()).hexdigest()
assert set(patched)=={'32','34','39','41','48','50'}
reject('modified_frozen_cell',lambda:rec.patch_cell(48,'pass',{}))

spec=importlib.util.spec_from_file_location('adapter_under_test',UP/'public_adapter.py');adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
runner=(OLD/'diagnosis/public_modules/runner.py').read_text(encoding='utf-8');runner=adapter.patched_runner(runner)
assert 'code=patch_cell(i,code,scope)' in runner
compile(runner,'patched_runner.py','exec')
for path in [HERE/'kernel.py',UP/'public_adapter.py',UP/'recovery.py']:ast.parse(path.read_text(encoding='utf-8'))
assert sha(HERE/'kernel.py')==sha(HERE/'launch/kernel.py')
old_kernel=(OLD/'kernel.py').read_text(encoding='utf-8');new_kernel=(HERE/'kernel.py').read_text(encoding='utf-8')
start="    stage('03_new_signal_features'";end="    save(ROOT/'pipeline_complete.json'"
assert old_kernel[old_kernel.index(start):old_kernel.index(end)]==new_kernel[new_kernel.index(start):new_kernel.index(end)],'Scientific R21/R22 stages changed'
report=dict(status='PASS_RECOVERY_RELEASE',files_checked=len(manifest['files']),queries=480,engine2_covered=479,
            verified_abstentions=1,removed_queries=0,exact_simulator_inputs=['ice','gl','n1'],
            original_partial_baseline_contract='PASS; remote cache-fusion replay must match at both480-query boundaries',
            negative_controls_rejected=negative,patched_cells=patched,patched_runner_sha256=hashlib.sha256(runner.encode()).hexdigest(),
            scientific_R21_R22_stages_unchanged=True,answers_read=False,gpu_used=False,
            recovery_manifest_sha256=sha(UP/'recovery_manifest.json'),kernel_sha256=sha(HERE/'kernel.py'))
(HERE/'release_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
