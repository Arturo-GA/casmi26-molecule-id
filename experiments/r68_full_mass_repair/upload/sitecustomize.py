"""sitecustomize payload: resource-only CPU limit inherited by subprocesses."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
try:
    import torch
    _r61_set_num_threads=torch.set_num_threads
    def _r61_cpu_one(requested):return _r61_set_num_threads(1)
    torch.set_num_threads=_r61_cpu_one
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
except ImportError:
    pass
