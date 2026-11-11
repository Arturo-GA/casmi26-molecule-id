import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import sys,time,ast,typing
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/r49_tims_public_reliability'))
from r49_common import read,save,sha,utc,disk
import numpy as np,pandas as pd,pyarrow as pa
from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator
pa.set_cpu_count(1);pa.set_io_thread_count(1)
t=time.monotonic();assert not (HERE/'RESULTS.json').exists()
paths=[HERE/'PROTOCOL.txt',HERE/'run.py',HERE/'sources/chem.py',HERE/'sources/fp_bits.npy',
    ROOT/'experiments/r55_pubchem_identity_audit/sources/INDEX.json',ROOT/'experiments/r55_pubchem_identity_audit/sources/README.md',
    ROOT/'experiments/r35_open_retrieval/catalogue/representations.parquet',ROOT/'experiments/r34_structural_finetuning/inputs/target_statistics.json',
    ROOT/'experiments/r32_representation_foundation/target_contract.json']
save(HERE/'INPUT_FREEZE.json',dict(utc=utc(),files={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in paths},rdkit=rdBase.rdkitVersion,seed=56056,queries_or_labels_read=False))
save(HERE/'launch_receipt.json',dict(utc=utc(),pid=os.getpid(),cpu_threads=1,gpu=False,local_free_gib=disk()))
bits=np.load(HERE/'sources/fp_bits.npy',allow_pickle=False)
assert bits.ndim==1 and len(bits)==len(np.unique(bits))==10226
available=bits[bits<4096];missing=np.setdiff1d(np.arange(4096),available)
assert np.all(available>=0)
# Extract ONLY the public fingerprint functions and their layout/cache constants.
# Other chemistry helpers and their mass tables are not executed or used.
source=ast.parse((HERE/'sources/chem.py').read_text(encoding='utf8'))
nodes=[]
for node in source.body:
    if isinstance(node,ast.FunctionDef) and node.name in {'_rdkit','_fp_gens','raw_fingerprint'}:nodes.append(node)
    if isinstance(node,ast.Assign) and any(isinstance(a,ast.Name) and a.id in {'_rd','FP_BLOCKS','FP_RAW_BITS'} for a in node.targets):nodes.append(node)
ns={'np':np,'Optional':typing.Optional}
exec(compile(ast.Module(body=nodes,type_ignores=[]),'public_fingerprint_functions_only','exec'),ns)
cat=pd.read_parquet(ROOT/'experiments/r35_open_retrieval/catalogue/representations.parquet',columns=['smiles','key'])
sample=np.sort(np.random.default_rng(56056).choice(len(cat),size=256,replace=False))
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
full=[];selected=[];raw_agreement=[]
for index in sample:
    smiles=str(cat.smiles.iloc[index]);m=Chem.MolFromSmiles(smiles);assert m is not None;Chem.RemoveStereochemistry(m)
    own=gen.GetFingerprintAsNumPy(m).astype(np.uint8);raw=ns['raw_fingerprint'](smiles)
    assert raw is not None and len(raw)==ns['FP_RAW_BITS'];raw_agreement.append(bool(np.array_equal(own,raw[:4096])))
    full.append(own);selected.append(raw[bits])
full=np.asarray(full,dtype=np.uint8);selected=np.asarray(selected,dtype=np.uint8)
assert all(raw_agreement)
positions=np.flatnonzero(bits<4096);assert np.array_equal(selected[:,positions],full[:,available])
lost=full[:,missing].sum(axis=1);total=full.sum(axis=1)
freq=np.asarray(read(ROOT/'experiments/r34_structural_finetuning/inputs/target_statistics.json')['fp_frequency'],dtype=float)
assert freq.shape==(4096,)
np.savez_compressed(HERE/'sample_features.npz',catalogue_rows=sample,full_morgan=full,public_selected=selected,available_positions=available,missing_positions=missing)
result=dict(status='DIRECT_PUBLIC_FINGERPRINT_REUSE_INCOMPATIBLE' if len(missing) else 'DEFINITION_GATE_PASSED_BYTES_NOT_YET_TESTED',utc=utc(),seconds=time.monotonic()-t,
    public_selected_bits=len(bits),raw_public_bits=int(ns['FP_RAW_BITS']),own_morgan_bits=4096,available_morgan_bits=len(available),missing_morgan_bits=len(missing),
    missing_bits_nonzero_in_fit=int(np.sum(freq[missing]>0)),raw_morgan_equality=sum(raw_agreement),sample_size=len(sample),
    molecules_with_lost_positive_bits=int(np.sum(lost>0)),mean_fraction_positive_bits_lost=float(np.mean(lost/np.maximum(total,1))),
    mean_active_morgan_bits=float(total.mean()),mean_lost_positive_bits=float(lost.mean()),
    public_block_selection={name:int(np.sum((bits>=start)&(bits<start+size))) for (name,size),start in zip(ns['FP_BLOCKS'],np.r_[0,np.cumsum([n for _,n in ns['FP_BLOCKS']])[:-1]])},
    labels_read=False,stored_binary_replay_performed=False,training_performed=False,gpu_used=False,new_submission=False,
    next_action='Evaluate fixed restricted-bit readout against full cached own-model control before any public projection or adapted target training')
save(HERE/'RESULTS.json',result)
# Independent numeric checks of the stored sample and omitted-bit counts.
with np.load(HERE/'sample_features.npz',allow_pickle=False) as z:
    assert all(z[k].dtype.kind!='O' for k in z.files)
    assert np.array_equal(z['public_selected'][:,positions],z['full_morgan'][:,z['available_positions']])
    assert result['missing_morgan_bits']==4096-result['available_morgan_bits']
    assert result['molecules_with_lost_positive_bits']==int((z['full_morgan'][:,z['missing_positions']].sum(axis=1)>0).sum())
for p,h in read(HERE/'INPUT_FREEZE.json')['files'].items():assert sha(ROOT/p)==h,p
save(HERE/'COMPLETED_REVIEW.json',dict(status='PASS',utc=utc(),samples=256,source_pins=len(paths),direct_reuse_gate=bool(len(missing)==0),
    results_sha256=sha(HERE/'RESULTS.json'),sample_sha256=sha(HERE/'sample_features.npz'),gpu_job_avoided=True,free_disk_gib=disk()))
save(HERE/'state.json',dict(experiment='R56',stage='COMPLETE_AUDITED_DEFINITION_GATE_FAILED',scientific_status=result['status'],active_process=False,updated_utc=utc()))
print(__import__('json').dumps(result,indent=2),flush=True)
