"""Feed blinded inputs to the already-audited R10 packer, in an R16-only folder."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import ctypes,json,sys
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];WORK=HERE/'work';WORK.mkdir(exist_ok=True)
ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
sys.path.insert(0,str(ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload'))
import pack_inference
pools=json.loads((HERE/'reservoir/candidate_pools.json').read_text())
# Input adapter only: these lists are mass-retrieved pools, NOT model rankings.
pd.DataFrame([dict(molecule_id=k,smiles=';'.join(v)) for k,v in pools.items()]).to_csv(WORK/'r10_baseline_0479.csv',index=False)
(WORK/'r10_candidate_context.json').write_text('{}')
sys.argv=['pack_inference',str(HERE/'reservoir'),str(WORK)];pack_inference.main()
