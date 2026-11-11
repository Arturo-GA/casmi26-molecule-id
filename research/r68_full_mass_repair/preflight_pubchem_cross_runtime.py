"""Source-only preflight on Python3.12/3.13, without optional NumPy install.

When NumPy is unavailable, an import-only stub raises if any numeric operation
is attempted. This is explicitly NOT a numerical/masking test on Python3.13.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
module_path=ROOT/'experiments/r68_full_mass_repair/pubchem_mask.py'
stubbed=False
if importlib.util.find_spec('numpy') is None:
    stub=types.ModuleType('numpy')
    def reject(name):raise AssertionError('NumPy operation requested in source-only preflight: '+name)
    stub.__getattr__=reject
    sys.modules['numpy']=stub
    stubbed=True
spec=importlib.util.spec_from_file_location('cross_runtime_pubchem_mask',module_path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
report=module.preflight_pubchem_sources(ROOT/'experiments/r61_full_base_bridge96/upload/public_0480.ipynb')
report['module_sha256']=hashlib.sha256(module_path.read_bytes()).hexdigest()
report['numpy_import_stub_used']=stubbed
out=ROOT/'experiments/r68_full_mass_repair/checks'/('PUBCHEM_SOURCE_CHAIN_PY'+str(sys.version_info.major)+str(sys.version_info.minor)+'.json')
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))
