"""Read-only source composition checks. No panels, weights, outputs or answers."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'experiments/r68_full_mass_repair'
SOURCE=ROOT/'research/r67_class3_generation_audit/source0480'
HERE=Path(__file__).resolve().parent

def load(name):
    spec=importlib.util.spec_from_file_location('review_'+name,EXP/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
def sha(text):return hashlib.sha256(text.encode()).hexdigest()

build=load('build');runner=load('runner_patch');pc=load('pubchem_mask');e2=load('engine2_mask')
checked={}
adapter=build.adapter_source()
compile(adapter,'public_adapter.py','exec')
assert 'reference={name:json.loads' not in adapter
assert "from full_audit import finish" in adapter
assert "R68_PAYLOAD=str(payload)" in adapter
assert "r68_final_0480.csv" in adapter
checked['adapter_no_legacy_312_reference_gate']=True
patched=runner.patched_runner((SOURCE/'modules/runner.py').read_text())
compile(patched,'runner.py','exec')
assert 'patch_pubchem_cell(code)' in patched and 'patch_backfill_cell(code)' in patched
assert 'finish_frozen(scope,root)' in patched
checked['all_three_retrieval_hooks_and_final_recovery_check']=True
for cell,patch in ((32,e2.patch_engine_cell),(34,pc.patch_pubchem_cell),(48,pc.patch_backfill_cell)):
    source=(SOURCE/'frozen'/f'cell_{cell:02d}.py').read_text()
    result=patch(source);compile(result,f'cell_{cell:02d}.py','exec')
    checked[f'cell_{cell}_patch_compiles']={'source_sha256':sha(source),'patched_sha256':sha(result)}

# Source-only assertion of exact local row contracts; no dataframe is loaded.
audit=(EXP/'full_audit.py').read_text()
for field in ('pubchem_before_pass1','pubchem_best_pool_fz_before_max','dreams_mass_fill_before_selection'):
    assert field in audit and field in (EXP/'pubchem_mask.py').read_text()
checked['receipt_stage_names_match']=True
outsiders=(SOURCE/'modules/outsiders.py').read_text()
tree=ast.parse(outsiders);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='source_lists')
returns=[n for n in ast.walk(fn) if isinstance(n,ast.Return)]
names=[ast.literal_eval(item.elts[0]) for item in returns[0].value.elts]
assert names==['fusion_overflow','engine2','main_tail','pubchem']
checked['outsider_sources']=names
code48=(SOURCE/'frozen/cell_48.py').read_text()
assert code48.count('safe_extend(_revised, _mass_candidates)')==1
assert "_extras.extend(_engine.get('smiles', []))" in code48
assert "_extras.extend(_pc.get('pc', []))" in code48
checked['dreams_single_retrieval_append_anchor']=True

for path in EXP.glob('*.py'):
    compile(path.read_text(encoding='utf-8'),str(path),'exec')
report={'status':'PASS_STATIC_COMPOSITION_ONLY','checks':checked,
        'source_only':True,'runtime_not_executed':True,'answers_loaded':False,
        'reviewed_sha256':{n:hashlib.sha256((EXP/n).read_bytes()).hexdigest() for n in
          ['build.py','runner_patch.py','integration.py','full_audit.py','kernel_template.py','pubchem_mask.py','engine2_mask.py']},
        'adapter_sha256':sha(adapter),'runner_sha256':sha(patched)}
(HERE/'ADAPTER_CONTRACT_REVIEW.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
