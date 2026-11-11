"""Read only public molecular metadata for exclusion, never model supervision."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
if os.name=='nt':
    import ctypes
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
import hashlib,json,sys,urllib.request
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parents[1]))
from tools.metric_key import metric_key
url='https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/main/data/MassSpecGym.tsv?download=true'
spool=HERE/'cache/msg_smiles.json'
if spool.exists():
    cached=json.loads(spool.read_text(encoding='utf-8'));smiles=set(cached['smiles']);n=cached['rows']
else:
    smiles=set();n=0
    with urllib.request.urlopen(url,timeout=120) as response:
        commit=response.headers.get('x-repo-commit')
        for chunk in pd.read_csv(response,sep='\t',usecols=['smiles'],chunksize=16384):
            smiles.update(chunk.smiles.dropna());n+=len(chunk)
            print('MSG metadata',n,len(smiles),flush=True)
    spool.write_text(json.dumps(dict(rows=n,smiles=sorted(smiles),repo_commit=commit)),encoding='utf-8')
official=pq.read_table(HERE.parents[1]/'experiments/b0_e00_metric_key/results/metric_keys.parquet',use_threads=False).to_pandas()
known=dict(zip(official.normalized_smiles,official.metric_key))
neural=pq.read_table(HERE/'cache/public_neural/molecules.parquet',use_threads=False).to_pandas();known.update(zip(neural.smiles,neural.key))
keys=set();reused=0
for i,s in enumerate(sorted(smiles)):
    k=known.get(s)
    if k is None:
        mol=Chem.MolFromSmiles(s)
        if mol is not None:Chem.RemoveStereochemistry(mol);k=known.get(Chem.MolToSmiles(mol))
    if k is None:k=metric_key(s)
    else:reused+=1
    if k:keys.add(k)
    if (i+1)%1000==0:print('MSG keys',i+1,'/',len(smiles),'reused',reused,flush=True)
keys=sorted(keys)
(HERE/'cache/msg_excluded_keys.json').write_text(json.dumps(dict(url=url,rows=n,smiles=len(smiles),keys=keys,role='exclusion_only'),indent=2),encoding='utf-8')
print('MSG identity exclusion COMPLETE',len(keys),flush=True)
