import base64,zlib,json,hashlib,subprocess,sys
from pathlib import Path
import datetime
def unpack(parts):return ''.join(zlib.decompress(base64.b64decode(s)).decode('utf8') for s in parts)
pre=(Path(__file__).resolve().parent/'prepare_offline.py').read_text(encoding='utf-8')
driver=(Path(__file__).resolve().parent/'kernel_driver.py').read_text(encoding='utf-8')
def sha(b):return hashlib.sha256(b).hexdigest()
def pack(obj):return base64.b64encode(zlib.compress(json.dumps(obj,sort_keys=True,separators=(',',':')).encode(),9)).decode()
cmd=pre+'\nprint("R78_PAYLOAD",base64.b64encode(zlib.compress(json.dumps(bundle_clean,sort_keys=True,separators=(",",":")).encode(),9)).decode())'
result=subprocess.run([sys.executable,'-B','-X','utf8','-u','-'],input=cmd.encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
if result.returncode: print(result.stderr.decode('utf8','replace')[-1800:]);raise SystemExit(2)
lines=result.stdout.decode().splitlines()
assert any(l.startswith('R78 FREEZE f20fc6406b990f7c7e8224ef51915765d1b8d83eddad2adf9c31bf7b2675c06d 9047bef0d18dd9fe98f2ed31b0ea7488fcef42161f010320c4f9739e0d3ab157') for l in lines)
data=json.loads(zlib.decompress(base64.b64decode(next(l.split(' ',1)[1] for l in lines if l.startswith('R78_PAYLOAD ')))))
assert set(data)=={'query','mask','sample','proposals'} and len(data['proposals'])==40
upstream=Path('research/r74_v589_audit/upstream')
nb=next(upstream.glob('*.ipynb'))
assert sha(nb.read_bytes())=='5ca30854be8f92e84a1510996ba71504537b849d3e7e2e77fd7c50ae2c1bf69c'
cells=json.loads(nb.read_bytes())['cells']
code={str(i):''.join(cells[i]['source']) for i in [5,6,12,13,14,15,16,17,18,20,21,23,24]}
hashes={i:sha(c.encode()) for i,c in code.items()};code.pop('12')
lock=json.loads(Path('experiments/r74_v589_amine_transfer/run/control_lock.json').read_bytes())
packed=dict(data=data,cells=code,cell_hashes=hashes,v80=lock['v80'],public=lock['public'])
body='PACK='+repr(pack(packed))+'\n'+driver
compile(body,'R78_kernel','exec')
meta=json.loads((upstream/'kernel-metadata.json').read_bytes())
print('R78 REQUEST',sha(body.encode()),len(body),flush=True)
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,ApiGetAcceleratorQuotaStatisticsRequest
api=KaggleApi();api.authenticate()
slug='jarturo/casmi26-r78-v589-frozen-analogs'
title='CASMI26 R78 V589 Frozen Analogs'
existing=api.kernels_list(mine=True,search=title)
assert not any(str(k.ref).strip('/').endswith(slug) for k in existing),'R78 already exists; reconcile before launch'
with api.build_kaggle_client() as client:
    kernel=client.kernels.kernels_api_client
    quota=kernel.get_accelerator_quota_statistics(ApiGetAcceleratorQuotaStatisticsRequest()).gpu_quota
    remaining=(quota.total_time_allowed-quota.time_used-quota.time_reserved).total_seconds()
    assert remaining>=12600,('GPU hours remaining',remaining/3600)
    req=ApiSaveKernelRequest()
    req.slug=slug;req.new_title=title;req.text=body
    req.language='python';req.kernel_type='script';req.is_private=True
    req.enable_gpu=True;req.enable_tpu=False;req.enable_internet=False
    req.dataset_data_sources=meta['dataset_sources']+['jarturo/casmi26-r69-paired-consumer-inputs']
    req.kernel_data_sources=meta['kernel_sources'];req.competition_data_sources=meta['competition_sources']
    req.machine_shape='NvidiaTeslaT4';req.session_timeout_seconds=12600
    receipt=kernel.save_kernel(req).to_dict()
    print('KAGGLE',json.dumps(receipt,default=str),flush=True)
    assert not receipt.get('error') and receipt.get('ref')=='/code/'+slug and all(not receipt.get(k) for k in ['invalidDatasetSources','invalidCompetitionSources','invalidKernelSources'])
    print('R78_ACCEPTED',datetime.datetime.now(datetime.timezone.utc).isoformat(),remaining,flush=True)