import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS'):os.environ[n]='1'
import json,base64,hashlib,requests,zlib,ast,io
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest,ApiGetKernelRequest,ApiListKernelSessionOutputRequest,ApiSaveKernelRequest
import pandas as pd,numpy as np
from sys import path
path.insert(0,'tools')
from metric_key import metric_key
api=KaggleApi();api.authenticate()
old='casmi26-r78-v589-frozen-analogs'
def digest(x):return hashlib.sha256(x).hexdigest()
def get(name):
    req=ApiDownloadKernelOutputRequest();req.owner_slug='jarturo';req.kernel_slug=old;req.version_number=1;req.file_path=name
    with api.build_kaggle_client() as c:r=c.kernels.kernels_api_client.download_kernel_output(req)
    if not isinstance(r,requests.Response):r=requests.get(r.url,stream=True,timeout=120)
    r.raise_for_status()
    with r:
        b=bytearray()
        for v in r.iter_content(65536):
            if len(b)+len(v)>120*1024*1024:raise ValueError(name)
            b.extend(v)
    return bytes(b)
def j(n):return json.loads(get(n))
def f(n):return pd.read_parquet(io.BytesIO(get(n)))
req=ApiGetKernelRequest();req.user_name='jarturo';req.kernel_slug=old
with api.build_kaggle_client() as c:kb=c.kernels.kernels_api_client.get_kernel(req).blob.source
assert digest(kb.encode())=='39311c40e9acc393399fcd2999b7917a962f0ab58aba3971b2b9d3cc3caeace0'
packed=json.loads(zlib.decompress(base64.b64decode(ast.literal_eval(kb.splitlines()[0][5:]))));data=packed['data']
assert digest(json.dumps(data,sort_keys=True,separators=(',',':')).encode())=='9047bef0d18dd9fe98f2ed31b0ea7488fcef42161f010320c4f9739e0d3ab157'
req=ApiListKernelSessionOutputRequest();req.user_name='jarturo';req.kernel_slug=old
with api.build_kaggle_client() as c:log=json.loads(c.kernels.kernels_api_client.list_kernel_session_output(req).log)
s='\n'.join(v['data'] for v in log)
assert 'R78_CELL_END 23' in s and "has no attribute 'exact_mass'" in s and 'R78_CELL_START 24' not in s
v43=j('v43_execution_receipt.json');assert not v43['placeholder_rows'] and not v43['main_errors'] and len(v43['processed_ids'])==40
for n in ('ice','gl'):
    stage=v43['stages'][n]
    assert stage['status']=='ok' and not stage.get('n_pred_fail') and not stage.get('n_feat_fail') and not stage.get('error') and not stage.get('returncode') and all(str(e).startswith(('smiles rejected (inchi round trip):','smiles rejected (element outside VALID_ATOM_NUM):','smiles rejected (elements ')) for e in stage.get('errors',[]))
guard=j('r68_frozen_recovery_check.json')
assert guard['pubchem']['remaining_forbidden']==guard['engine2']['remaining_forbidden']==0
for n in ['neural_public','neural_ours','neural_candidate_features']:
    nf=f(n+'.parquet');assert nf.molecule_id.nunique()==40 and nf.neural_ok.all() and np.isfinite(nf.neural_score).all()
v8=j('v8_report.json');assert v8['mass']['status']=='on' and v8['mass_lead']['status']=='ran'
px=pd.read_csv(io.BytesIO(get('spectral_parallax_audit.csv')));assert not px.reason.fillna('').str.startswith('error').any()
assert '"time_budget_exceeded": false' in s and '"status": "applied"' in s
raw=get('submission.csv');table=pd.read_csv(io.BytesIO(raw),dtype=str,keep_default_na=False);ids=sorted(data['proposals'])
assert table.molecule_id.tolist()==ids and all(x==25 for x in table.smiles.str.split(';').map(len))
ev=f('frozen_candidate_evidence.parquet')[['molecule_id','library_max']].drop_duplicates().sort_values('molecule_id')
assert ev.molecule_id.tolist()==ids
gen={}
trace=get('r68_engine1_trace.jsonl')
for line in trace.splitlines():
    t=json.loads(line);gen[t['query_id']]=list(sorted(set(metric_key(x['smiles']) for x in t['generated_proposals'])))
assert set(gen)==set(ids)
bundle=dict(data=data,csv=base64.b64encode(raw).decode(),baseline_pre_ext_sha=digest(raw),generated=gen,trace_sha=digest(trace),
    confidence=dict(zip(ev.molecule_id,ev.library_max)),core_v43_sha=digest(json.dumps(v43,sort_keys=True,separators=(',',':')).encode()),engine2=guard['engine2_coverage'],
    apex=packed['cells']['24'],apex_sha=packed['cell_hashes']['24'])
print('FROZEN CHECKPOINT',len(raw),len(ids),digest(raw),len(trace),flush=True)
driver=(Path(__file__).resolve().parent/'resume_extlib_cpu.py').read_text(encoding='utf8')
frozen='c002cc95a04d45be28a4705a31bce6349124f0ad19fdc1d760a7d5adcbffe362'
assert bundle['baseline_pre_ext_sha']==frozen
clean=json.dumps(bundle,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
body='EXPECTED='+repr(digest(clean))+'\nPACK='+repr(base64.b64encode(zlib.compress(clean,9)).decode())+'\n'+driver
compile(body,'r78_cpu','exec')
title='CASMI26 R78 V589 Extlib Resume CPU';slug='jarturo/casmi26-r78-v589-extlib-resume-cpu'
assert not any(str(k.ref).endswith(slug) for k in api.kernels_list(mine=True,search=title))
req=ApiSaveKernelRequest();req.slug=slug;req.new_title=title;req.text=body
req.language='python';req.kernel_type='script';req.enable_gpu=False;req.enable_tpu=False;req.is_private=True;req.enable_internet=False
req.dataset_data_sources=['metric/rdkit-2026-3-3-wheel','takumuhata/casmi26-extlib','samartalwar/casmi-2026-spectral-library-massbankharmonized','jarturo/casmi26-r69-paired-consumer-inputs'];req.session_timeout_seconds=1800
with api.build_kaggle_client() as k:r=k.kernels.kernels_api_client.save_kernel(req).to_dict()
print('CPU_ACCEPT',r,'kernel_sha',digest(body.encode()),'checkpoint',frozen,flush=True)
assert r.get('versionNumber')==1 and not r.get('error') and not r.get('invalidDatasetSources') and r.get('ref')=='/code/'+slug
