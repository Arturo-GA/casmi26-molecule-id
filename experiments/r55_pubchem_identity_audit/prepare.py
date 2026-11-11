import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import sys,json,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/r49_tims_public_reliability'))
from r49_common import read,save,sha,utc,disk
sys.path.insert(0,str(ROOT/'tools'))
from metric_key import plain_key
import numpy as np
assert not (HERE/'PREPARED.json').exists()
spec=importlib.util.spec_from_file_location('r55_fixture',HERE/'kernel_template.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
fixture=np.asarray(['','AAAAAAAAAAAAAA','BBBBBBBBBBBBBB','AAAAAAAAAAAAAA','ZZZZZZZZZZZZZZ'],dtype='S14')
hits=np.concatenate(list(m.matched_indices(fixture,['AAAAAAAAAAAAAA','YYYYYYYYYYYYYY'],chunk_size=2)))
assert hits.tolist()==[1,3]
save(HERE/'checks/PREFLIGHT.json',dict(status='PASS',utc=utc(),chunked_membership=True,duplicates_preserved=True,empty_and_outside_keys_rejected=True))
labels=read(ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/labels.json')
keys=set()
for label in labels:
    keys.add(label['key']);p=plain_key(label['smiles']);assert p;keys.add(p)
payload=dict(answer_aware_diagnostic=True,never_use_as_prediction_pool=True,cohort='512 already observed R10 external cases',lookup_keys=sorted(keys))
save(HERE/'DIAGNOSTIC_INPUT.json',payload)
expected=read(ROOT/'experiments/r54_pubchem_open_windows/output_v2/SOURCE_FREEZE.json')['files']
expected['pc_ik14.npy']=read(HERE/'sources/MANIFEST_ANNOTATIONS.json')['files']['pc_ik14.npy']
save(HERE/'EXPECTED_SOURCE_HASHES.json',expected)
source=(HERE/'kernel_template.py').read_text(encoding='utf8')
for marker,value in [('__TARGET_JSON_PLACEHOLDER__',payload),('__EXPECTED_JSON_PLACEHOLDER__',expected)]:
    assert source.count(repr(marker))==1
    source=source.replace(repr(marker),repr(json.dumps(value,separators=(',',':'),allow_nan=False)))
compile(source,'kernel.py','exec');launch=HERE/'launch';launch.mkdir(exist_ok=True)
(launch/'kernel.py').write_text(source,encoding='utf8')
metadata=dict(id='jarturo/casmi26-r55-pubchem-identity-audit',title='CASMI26 R55 PubChem Identity Audit',code_file='kernel.py',language='python',kernel_type='script',
    is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=False,dataset_sources=['dmitriigluzdov/casmi26-pubchem-popularity-prior'],kernel_sources=[],competition_sources=[],model_sources=[])
save(launch/'kernel-metadata.json',metadata)
files=[HERE/'PROTOCOL.txt',HERE/'DIAGNOSTIC_INPUT.json',HERE/'EXPECTED_SOURCE_HASHES.json',HERE/'kernel_template.py',HERE/'prepare.py',launch/'kernel.py',launch/'kernel-metadata.json',
    ROOT/'tools/metric_key.py',ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/labels.json']
save(HERE/'PREPARED.json',dict(utc=utc(),status='READY_FOR_SINGLE_PUSH',files={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in files},free_disk_gib=disk(),lookup_keys=len(keys),answer_aware_diagnostic=True))
save(HERE/'state.json',dict(experiment='R55',stage='PREPARED_NOT_LAUNCHED',active_process=False,kernel_ref=metadata['id'],updated_utc=utc()))
print('R55 diagnostic ready,',len(keys),'known-answer lookup keys; NOT blind prediction.')
