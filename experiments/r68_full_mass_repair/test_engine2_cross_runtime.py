"""Stdlib-only regression on the actual .480 B64 -> frozen -> runner source.

Works on clean Python 3.12 and 3.13. NumPy is only an import stub; no numerical
code, query, model, labels or inference is executed.
"""
import os,sys
sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import ast,base64,hashlib,importlib.util,json,types
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.modules['numpy']=types.ModuleType('numpy')
sys.path.insert(0,str(HERE))
import engine2_mask as patch
from runner_patch import patched_runner

def main():
    source=ROOT/'experiments/r61_full_base_bridge96/upload/public_0480.ipynb'
    raw=source.read_bytes();source_sha=hashlib.sha256(raw).hexdigest()
    assert source_sha=='dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
    notebook=json.loads(raw);outer=''.join(notebook['cells'][11]['source'])
    bindings={}
    # Only literal assignments from real original materialisation cell. No
    # external notebook code is executed.
    for node in ast.parse(outer).body:
        if not isinstance(node,ast.Assign) or len(node.targets)!=1:continue
        target=node.targets[0]
        if isinstance(target,ast.Name) and target.id in ('MODULES','MODULE_SHA256','FROZEN_B64','FROZEN_SHA256'):
            bindings[target.id]=ast.literal_eval(node.value)
        elif isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name) and target.value.id=='MODULES':
            bindings['MODULES'][ast.literal_eval(target.slice)]=ast.literal_eval(node.value)
    original_runner=bindings['MODULES']['runner.py']
    assert hashlib.sha256(original_runner.encode()).hexdigest()==bindings['MODULE_SHA256']['runner.py']
    frozen_bytes=base64.b64decode(bindings['FROZEN_B64'])
    assert hashlib.sha256(frozen_bytes).hexdigest()==bindings['FROZEN_SHA256']
    frozen=json.loads(frozen_bytes);code=''.join(frozen['cells'][32]['source'])
    local=(ROOT/'research/r67_class3_generation_audit/source0480/frozen/cell_32.py').read_text(encoding='utf-8')
    assert code==local
    adapted_runner=patched_runner(original_runner)
    compile(adapted_runner,'patched_actual_runner','exec')
    # The actual runner obtains code by join(c['source']) immediately before
    # patch_engine_cell. Execute exactly that source-selection expression.
    chain={"c":frozen['cells'][32],"patch_engine_cell":patch.patch_engine_cell}
    exec("code=''.join(c['source'])\ncode=patch_engine_cell(code)",chain)
    compile(chain['code'],'actual_chain_cell32','exec')
    assignment=next(n for n in ast.parse(code).body if isinstance(n,ast.Assign)
                    and any(isinstance(t,ast.Name) and t.id=='ENG_FILES' for t in n.targets))
    files=ast.literal_eval(assignment.value)
    body=files['casmi_engine.py'];nodes={n.name:n for n in ast.parse(body).body if isinstance(n,ast.FunctionDef)}
    digests={name:dict(default=hashlib.sha256(ast.dump(nodes[name],include_attributes=False).encode()).hexdigest(),
                      canonical=hashlib.sha256(patch._canonical_ast(nodes[name]).encode()).hexdigest(),expected=pin)
             for name,pin in patch.FUNCTION_PINS.items()}
    assert all(row['canonical']==row['expected'] for row in digests.values())
    old_failed=any(row['default']!=row['expected'] for row in digests.values())
    assert old_failed==(sys.version_info[:2]>=(3,13)), 'Regression did not reproduce expected runtime difference'
    original_serializer=patch._canonical_ast;old_error=None
    try:
        patch._canonical_ast=lambda node:ast.dump(node,include_attributes=False)
        try:patch.patch_engine_cell(code)
        except ValueError as exc:old_error=str(exc)
    finally:patch._canonical_ast=original_serializer
    assert (old_error is not None)==old_failed
    if old_failed:assert old_error=='Cell32 Engine2 source differs: pool_window'
    assert patch.patch_engine_cell(code)==chain['code']
    # Function SHA uses inspect.getsource after installation, so exercise it
    # independently on original function definitions (bodies never called).
    original_file=HERE/'source_engine2/casmi_engine.py'
    assert original_file.read_text(encoding='utf-8')==body
    namespace={'__name__':'technical_source_only'}
    exec(compile(ast.Module(body=[nodes[n] for n in patch.FUNCTION_PINS],type_ignores=[]),str(original_file),'exec'),namespace)
    assert all(patch._function_sha(namespace[name])==pin for name,pin in patch.FUNCTION_PINS.items())
    # Real semantic mutation must still fail closed.
    altered=dict(files);old='    a = np.searchsorted(POOL["mass"], t * (1 - ppm / 1e6), "left")'
    assert body.count(old)==1
    altered['casmi_engine.py']=body.replace(old,old.replace('ppm / 1e6','(ppm + 1) / 1e6'))
    changed=code.replace(ast.get_source_segment(code,assignment),'ENG_FILES = '+repr(altered),1)
    try:patch.patch_engine_cell(changed)
    except ValueError as exc:assert str(exc)=='Cell32 Engine2 source differs: pool_window'
    else:raise AssertionError('Real semantic mutation passed the source guard')
    result=dict(status='PASS',python=sys.version,source_sha256=source_sha,frozen_sha256=bindings['FROZEN_SHA256'],
                old_default_guard_would_fail=old_failed,old_guard_actual_error=old_error,new_guard_passes=True,pins_unchanged=True,
                real_semantic_mutation_rejected=True,digests=digests,queries_read=False,labels_read=False,
                model_or_numerical_code_executed=False,numpy='import stub only',chain='public0480 literal/B64 -> frozen cell32 -> patched actual runner',
                engine2_mask_sha256=hashlib.sha256(Path(patch.__file__).read_bytes()).hexdigest())
    folder=HERE/'checks';folder.mkdir(exist_ok=True)
    path=folder/('ENGINE2_CROSS_RUNTIME_'+str(sys.version_info.major)+str(sys.version_info.minor)+'.json')
    path.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2));print(path)
if __name__=='__main__':main()
