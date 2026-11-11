"""Check masked-reference contracts, query schema, CUDA before full inference."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
start=time.monotonic();payload=Path(sys.argv[1]).resolve();work=Path(sys.argv[2]).resolve();sys.path.insert(0,str(payload))
subprocess.run([sys.executable,str(payload/'rdkit_bootstrap.py')],check=True,timeout=300)
import numpy as np
import pyarrow.parquet as pq
import torch
from rdkit import rdBase
from check_contracts import run_checks
from public_adapter import patched_runner
torch.set_num_threads(1);assert torch.cuda.is_available() and rdBase.rdkitVersion=='2026.03.3'
schema=set(pq.read_schema(payload/'queries.parquet').names)
allowed={'molecule_id','spectrum_id','ms2_mzs','ms2_normalized_intensities','base_peak_intensity','adduct','ionization_mode','instrument_type','precursor_mz','collision_energy_orig','collision_energy_ev','collision_energy_orig_units'}
assert schema==allowed
q=pq.read_table(payload/'queries.parquet',use_threads=False);assert len(set(q.column('molecule_id').to_pylist()))==100
result=run_checks(work/'fixtures')
x=torch.arange(128,device='cuda',dtype=torch.float64);assert torch.equal((x*x).cpu(),torch.arange(128,dtype=torch.float64)**2)
result.update(gpu=torch.cuda.get_device_name(),rdkit=rdBase.rdkitVersion,queries=100,spectra=len(q),query_column_allowlist=True,seconds=time.monotonic()-start)
(work/'preflight.json').write_text(json.dumps(result,indent=2));print('R23 PREFLIGHT',json.dumps(result),flush=True)
