"""CPU1 plumbing smoke. Compile exact cells; replace execution by technical fixtures.

No query panel, weights, prediction, answer, reserve or evaluation is opened.
"""
import os, sys
sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import ast, builtins, contextlib, hashlib, importlib.util, io, json, types, uuid
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'research/r67_class3_generation_audit/source0480'
sys.path.insert(0,str(HERE))
from runner_patch import patched_runner
from build import adapter_source

def main():
    folder=HERE/'checks'/('runner_'+uuid.uuid4().hex[:8]);folder.mkdir(parents=True)
    original=(SOURCE/'modules/runner.py').read_text(encoding='utf-8')
    patched=patched_runner(original)
    compile(adapter_source(),'adapter_contract','exec')
    hooks=[];cells=[];scopes=[]
    # No original cell is executed: its final patched code is compiled first,
    # then a minimal fixture supplies only the variables the runner requires.
    def cell_compile(text,filename,mode,*args,**kwargs):
        checked=builtins.compile(text,filename,mode,*args,**kwargs)
        if not filename.startswith('pipeline_cell_'):
            return checked
        number=int(filename.rsplit('_',1)[1]);cells.append(number)
        fixture='pass'
        if number==37:
            fixture="_EXTERNAL_REFERENCE_STATE={'path':'fixture','error':None};E=object();V=object()"
        if number==39:
            fixture="""import pandas as pd
te=pd.DataFrame({'molecule_id':['TECH_'+str(i) for i in range(20)]})
BASE={x:([x+'smiles'],[],0.) for x in te.molecule_id}
ENG={x:{'smiles':[]} for x in te.molecule_id}
PC={x:{'pc':[]} for x in te.molecule_id}
PREFUSION_LISTS={};IS_RERUN=True;candidate_promotion_evidence={}
"""
        return builtins.compile(fixture,filename+'_technical_fixture',mode)
    integration=types.ModuleType('integration')
    def cache(scope):hooks.append('mask_cache')
    def install(scope):
        assert scope['_EXTERNAL_REFERENCE_STATE']['path']=='fixture'
        assert 'E' in scope and 'V' in scope
        hooks.append('install_main');scopes.append(scope)
    def finish(scope,root):
        assert scope is scopes[0] and Path(root)==folder
        hooks.append('finish_frozen')
    integration.mask_main_caches=cache;integration.install_main=install;integration.finish_frozen=finish
    exporter=types.ModuleType('export_evidence')
    exporter.export=lambda scope,root:hooks.append('export')
    ipython=types.ModuleType('IPython');ipython_display=types.ModuleType('IPython.display')
    ipython_display.display=lambda *a,**k:None
    substitutes={'integration':integration,'export_evidence':exporter,'IPython':ipython,'IPython.display':ipython_display}
    previous={name:sys.modules.get(name) for name in substitutes}
    sys.modules.update(substitutes)
    source=SOURCE/'frozen.ipynb';sha=hashlib.sha256(source.read_bytes()).hexdigest()
    argv=sys.argv[:];cwd=Path.cwd();old_env=os.environ.get('R61_COMP')
    os.environ['R61_COMP']=str(folder/'synthetic_comp')
    try:
        sys.argv=['runner.py',str(source),sha,str(folder)]
        with contextlib.redirect_stdout(io.StringIO()):
            exec(builtins.compile(patched,'r68_exact_runner','exec'),{'__name__':'__main__','compile':cell_compile})
    finally:
        sys.argv=argv;os.chdir(cwd)
        if old_env is None:os.environ.pop('R61_COMP',None)
        else:os.environ['R61_COMP']=old_env
        for name,value in previous.items():
            if value is None:sys.modules.pop(name,None)
            else:sys.modules[name]=value
    assert hooks==['mask_cache','install_main','export','finish_frozen'],hooks
    assert all(i not in cells for i in (6,9,12,14,16,18,20))
    assert all(i in cells for i in (28,32,34,36,37,39,48))
    contexts=json.loads((folder/'r61_candidate_context.json').read_text())
    assert len(contexts)==20 and contexts['TECH_0']==['TECH_0smiles']
    receipt=json.loads((folder/'execution_receipt.json').read_text())
    assert receipt['processed_molecules']==20 and receipt['source_adaptations']
    result=dict(status='PASS_TECHNICAL_RUNNER_PLUMBING',cpu_threads=1,original_cells_compiled=cells,
        hooks=hooks,queries_loaded=False,original_cell_code_executed=False,
        answers_loaded=False,weights_loaded=False,gpu_used=False,
        frozen_source_sha256=sha,patched_runner_sha256=hashlib.sha256(patched.encode()).hexdigest())
    (folder/'RESULT.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2));print(folder)
if __name__=='__main__':main()
