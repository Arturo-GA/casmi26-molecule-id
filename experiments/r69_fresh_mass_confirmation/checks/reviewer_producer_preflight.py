"""Independent real-source preflight on3.12/3.13; no data or model execution."""
import hashlib
import importlib.util
import json
import platform
import sys
import types
from pathlib import Path

HERE=Path(__file__).resolve().parent
R69=HERE.parent
ROOT=HERE.parents[2]
sys.dont_write_bytecode=True
sys.path.insert(0,str(R69))
stubbed=False
try:
    import numpy
except ModuleNotFoundError:
    # Only AST/string patch functions are allowed; accidental numerical work fails.
    numpy=types.ModuleType('numpy')
    def reject(name):raise RuntimeError('Numerical access forbidden in source-only test: '+name)
    numpy.__getattr__=reject
    sys.modules['numpy']=numpy
    stubbed=True
import producer_preflight as preflight


def main():
    payload=ROOT/'experiments/r61_full_base_bridge96/upload'
    receipt=preflight.check(payload)
    assert receipt['selected_cells']==[2,5,26,28,30,32]
    assert receipt['stops_after_cell']==32 and not receipt['old_engine2_cache_used']
    origin=ROOT/'experiments/r68_full_mass_repair/output_v2/baseline_observer/eng'
    compared={}
    for name,digest in receipt['emitted_source_sha256'].items():
        old=hashlib.sha256((origin/name).read_bytes()).hexdigest()
        assert digest==old,('Original Engine2 runtime code changed',name)
        compared[name]=digest
    result=dict(status='PASS_REAL_PRODUCER_SOURCE_PREFLIGHT',python=platform.python_version(),
                selected_cells=receipt['selected_cells'],emitted_exactly_equal_r68_v2=True,
                emitted_sha256=compared,cell_source_receipts=receipt['cells'],
                preflight_sha256=hashlib.sha256((R69/'producer_preflight.py').read_bytes()).hexdigest(),
                engine2_mask_sha256=hashlib.sha256((R69/'engine2_mask.py').read_bytes()).hexdigest(),
                numpy_stubbed=stubbed,numerical_execution=False,data_loaded=False,gpu_used=False)
    out=HERE/('reviewer_producer_preflight_py'+''.join(platform.python_version_tuple()[:2])+'.json')
    out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],python=result['python'],numpy_stubbed=stubbed,output=str(out))))


if __name__=='__main__':main()
