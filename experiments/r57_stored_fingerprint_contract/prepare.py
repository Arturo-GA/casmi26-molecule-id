import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/r49_tims_public_reliability'))
from r49_common import read,save,sha,utc,disk
import numpy as np
assert not (HERE/'PREPARED.json').exists()
r55=ROOT/'experiments/r55_pubchem_identity_audit';r56=ROOT/'experiments/r56_public_fingerprint_contract'
# Public metadata and source hashes only: no oracle matches or answers loaded.
expected=dict(index_sha256=sha(r55/'sources/INDEX.json'),reader_sha256=sha(r55/'sources/fingerprint_index.py'),
    fp_bits_sha256=sha(r56/'sources/fp_bits.npy'),tier_files=read(ROOT/'experiments/r54_pubchem_open_windows/output_v2/SOURCE_FREEZE.json')['files'])
save(HERE/'EXPECTED.json',expected)
index=read(r55/'sources/INDEX.json');parts=index['collections']['pubchem']['parts'];n=index['collections']['pubchem']['rows']
assert sum(p['rows'] for p in parts)==n==105875489
boundary=[v for p in parts for v in (p['start'],p['start']+p['rows']-1)]
samples=np.unique(np.r_[np.random.default_rng(57057).choice(n,size=256,replace=False),boundary])
assert len(samples)==len(np.unique(samples)) and samples.min()>=0 and samples.max()<n
save(HERE/'PREFLIGHT.json',dict(status='PASS',utc=utc(),samples=len(samples),storage_parts=len(parts),seed=57057,
    source_container_bytes=sum(x['bytes'] for x in index['containers'].values()),labels_or_queries_read=False,local_free_gib=disk()))
source=(HERE/'kernel_template.py').read_text(encoding='utf8');assert source.count("'__EXPECTED_JSON_PLACEHOLDER__'")==1
source=source.replace("'__EXPECTED_JSON_PLACEHOLDER__'",repr(json.dumps(expected,separators=(',',':'),allow_nan=False)))
compile(source,'kernel.py','exec');launch=HERE/'launch';launch.mkdir(exist_ok=True)
(launch/'kernel.py').write_text(source,encoding='utf8')
metadata=dict(id='jarturo/casmi26-r57-stored-fingerprint-contract',title='CASMI26 R57 Stored Fingerprint Contract',code_file='kernel.py',language='python',kernel_type='script',
    is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=False,dataset_sources=['dmitriigluzdov/casmi26-pubchem-popularity-prior','ahmedberatozer/casmi26-v2-pool'],
    kernel_sources=[],competition_sources=[],model_sources=[])
save(launch/'kernel-metadata.json',metadata)
paths=[HERE/'PROTOCOL.txt',HERE/'prepare.py',HERE/'kernel_template.py',HERE/'EXPECTED.json',launch/'kernel.py',launch/'kernel-metadata.json',r55/'sources/INDEX.json',r55/'sources/fingerprint_index.py',r56/'sources/fp_bits.npy']
save(HERE/'PREPARED.json',dict(utc=utc(),files={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in paths},label_access=False))
save(HERE/'state.json',dict(experiment='R57',stage='PREPARED_NOT_LAUNCHED',active_process=False,updated_utc=utc(),kernel_ref=metadata['id']))
print('R57 source preflight ready:',len(samples),'rows across',len(parts),'parts; no labels, no GPU.')
