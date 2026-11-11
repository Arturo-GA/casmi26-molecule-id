"""Real embedded-source/cache preflight on 3.12/3.13; no model execution."""
import os,sys
sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json,platform,types
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--payload',required=True)
parser.add_argument('--allow-source-only-numpy-stub',action='store_true')
args=parser.parse_args()
here=Path(__file__).resolve().parent
payload=Path(args.payload).resolve()
sys.path[:0]=[str(here.parent),str(payload)]
numpy_stub=False
try:
    import numpy
except ModuleNotFoundError:
    assert args.allow_source_only_numpy_stub,'NumPy missing; explicit source-only stub permission required'
    module=types.ModuleType('numpy')
    def unavailable(name):
        raise RuntimeError('Unexpected numerical NumPy access in source-only preflight: '+name)
    module.__getattr__=unavailable
    sys.modules['numpy']=module
    numpy_stub=True
import source_preflight
result=source_preflight.check(payload)
result['technical_check_numpy_stub']=numpy_stub
result['technical_check_purpose']='patch/compile/cache provenance; no numerical inference'
result['scientific_validation']=False
target=here/('SOURCE_PREFLIGHT_PY'+str(sys.version_info.major)+str(sys.version_info.minor)+'.json')
target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(status=result['status'],python=platform.python_version(),numpy_stub=numpy_stub,
    source_sha256=result['source_sha256'],engine2_mode=result['engine2_execution_mode'],
    cells=result['cells'],models_executed=False)))
