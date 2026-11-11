import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
import sys,json,importlib.util,gzip
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/r49_tims_public_reliability'))
from r49_common import read,save,sha,utc,loadz,disk
import numpy as np
R37=ROOT/'experiments/r37_strong_base_transfer'
assert not (HERE/'PREPARED.json').exists(),'Do not regenerate a prepared launch without reconciliation'
spec=importlib.util.spec_from_file_location('r54_extract_fixture',HERE/'kernel_template.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
fixture=HERE/'checks/extraction_fixture'
strings=[b'C',b'CC',b'CCC',b'CCCC'];buf=np.frombuffer(b''.join(strings),dtype=np.uint8);off=np.r_[0,np.cumsum([len(x) for x in strings])]
queries=[dict(molecule_id='q1',neutral=[100.,100.001],precursor=[101.,101.001]),
         dict(molecule_id='q2',neutral=[200.],precursor=[201.]),dict(molecule_id='q3',neutral=[300.],precursor=[301.])]
survey=module.extract(np.asarray([99.99,100.,100.001,200.]),off,buf,queries,fixture)
z=loadz(fixture/'query_windows.npz');assert z['source_rows'].tolist()==[1,2,3]
assert z['indices'].tolist()==[0,1,2] and z['offsets'].tolist()==[0,2,3,3]
assert z['query_ids'].dtype.kind=='U'
with gzip.open(fixture/'unique_structures.jsonl.gz','rt',encoding='utf8') as f:
    records=[json.loads(line) for line in f]
assert [x['smiles'] for x in records]==['CC','CCC','CCCC']
save(HERE/'checks/PREFLIGHT.json',dict(status='PASS',utc=utc(),overlapping_views_deduplicated=True,empty_window_preserved=True,raw_bytes_decoded=True,npz_no_pickle=True))
pools=read(R37/'inputs/candidate_pools.json');spectra=loadz(R37/'inputs/spectra.npz');queries=[]
for q,p in enumerate(pools):
    ix=np.flatnonzero(spectra['query']==q)
    queries.append(dict(molecule_id=p['molecule_id'],neutral=spectra['neutral'][ix].tolist(),precursor=spectra['precursor'][ix].tolist()))
assert len(queries)==512 and sum(len(x['neutral']) for x in queries)==875
save(HERE/'queries.json',queries)
encoded=json.dumps(queries,separators=(',',':'),allow_nan=False)
source=(HERE/'kernel_template.py').read_text(encoding='utf8')
needle="'__QUERY_JSON_PLACEHOLDER__'";assert source.count(needle)==1
source=source.replace(needle,repr(encoded));compile(source,'kernel.py','exec')
launch=HERE/'launch';launch.mkdir(exist_ok=True)
(launch/'kernel.py').write_text(source,encoding='utf8')
metadata=dict(id='jarturo/casmi26-r54-pubchem-open-windows',title='CASMI26 R54 PubChem Open Mass Windows',code_file='kernel.py',language='python',kernel_type='script',
    is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=False,
    dataset_sources=['ahmedberatozer/casmi26-pubchem-tier'],kernel_sources=[],competition_sources=[],model_sources=[])
save(launch/'kernel-metadata.json',metadata)
paths=[HERE/'PROTOCOL.txt',HERE/'queries.json',HERE/'kernel_template.py',HERE/'prepare.py',launch/'kernel.py',launch/'kernel-metadata.json',R37/'inputs/spectra.npz',R37/'inputs/candidate_pools.json']
save(HERE/'PREPARED.json',dict(status='READY_FOR_SINGLE_PUSH',utc=utc(),queries=512,spectra=875,files={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in paths},free_disk_gib=disk(),labels_embedded=False))
save(HERE/'state.json',dict(experiment='R54',stage='PREPARED_NOT_LAUNCHED',active_process=False,updated_utc=utc(),kernel_ref=metadata['id']))
print('R54 ready, query-only, no GPU, no labels, synthetic mass-window/serialization preflight PASS.')
