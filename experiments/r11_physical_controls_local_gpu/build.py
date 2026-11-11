"""Assemble audited R8 training code plus two explicitly defined control arms."""
import ast,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;R8=HERE.parent/'r8_physical_evidence_gpu';R6=HERE.parent/'r6_multiview_transfer_gpu'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def functions(path,names):
    s=Path(path).read_text(encoding='utf-8');tree=ast.parse(s);found={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    return '\n\n'.join(ast.get_source_segment(s,found[name]) for name in names)+'\n'
header='''import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
if os.name=='nt':
    import ctypes
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
'''
model=(R8/'model.py').read_text(encoding='utf-8')
# Explicit cache progress and a wall-clock guard; inference math is unchanged.
needle='        mids=unique[start:start+96]'
assert model.count(needle)==1
model=model.replace(needle,"        if time.time()>deadline:raise RuntimeError('Molecular cache deadline')\n"+needle+"\n        if start%9600==0:log(f'CACHE {seed} molecules {start}/{len(unique)}')")
needle="        ids=np.arange(start,min(start+32,len(data.panel)));p,m,v=data.views(ids)"
assert model.count(needle)==1
model=model.replace(needle,"        if start%2048==0:log(f'CACHE {seed} queries {start}/{len(data.panel)}')\n"+needle)
source='"""'+(HERE/'PROTOCOL.txt').read_text(encoding='utf-8')+'\n"""\n'+header+'\n'+model+'\n'
source+=functions(R8/'kernel.py',['objective','step','snapshot','fit'])
source+=functions(R6/'evaluation.py',['dependency_groups','paired_interval'])
source+='\n'+(HERE/'controls.py').read_text(encoding='utf-8')+'\n'+(HERE/'runtime.py').read_text(encoding='utf-8')
ast.parse(source);(HERE/'kernel.py').write_bytes(source.encode('utf-8'))
weights={}
for seed in (8601,8602,8603):
    name=f'model_late_{seed}.pt';weights[name]=sha(R6/'remote_output'/name)
    for arm in ('coverage','differential','scrambled'):
        name=f'model_{arm}_{seed}.pt';weights[name]=sha(R8/'remote_output'/name)
manifest=dict(experiment='R11-PHYSICAL-CONTROLS',kernel_sha256=sha(HERE/'kernel.py'),r6_manifest_sha256=sha(R6/'upload/input_manifest.json'),r8_manifest_sha256=sha(R8/'upload/r8_manifest.json'),weights=weights,
    source_files={str(p.relative_to(HERE.parents[1])):sha(p) for p in (HERE/'PROTOCOL.txt',HERE/'controls.py',HERE/'runtime.py',R8/'model.py',R8/'kernel.py',R6/'evaluation.py')},new_arms=['descriptors','permuted_all'],new_models=6,local_gpu=True,competition_submission=False)
(HERE/'build_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(manifest['kernel_sha256'])
