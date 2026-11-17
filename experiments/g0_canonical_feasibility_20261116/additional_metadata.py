"""Read two preselected public schema/code files; execute neither."""
import json,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
from kaggle.api.kaggle_api_extended import KaggleApi
CPU0,WALL0=time.process_time(),time.monotonic()
limits.resource_limits();limits.DATA=HERE/'data';limits.DATASET='dmitriigluzdov/casmi26-pubchem-popularity-prior';limits.VERSION=13;limits.FILE='__none__';limits.STORAGE_LIMIT=30*1024**2
inv=json.loads((HERE/'INVENTORY.json').read_text());sizes={r['name']:r['bytes'] for r in inv['files']}
mode='formula_provenance' if len(sys.argv)>1 and sys.argv[1]=='formula_provenance' else 'layout'
files=('MANIFEST_FP_V1.json','FILE_DESCRIPTIONS.json') if mode=='formula_provenance' else ('INDEX.json','fingerprint_index.py')
prior=json.loads((HERE/'PROBE.json').read_text())
if mode=='formula_provenance':prior['downloaded_body_bytes']=json.loads((HERE/'ADDITIONAL.json').read_text())['total_body_bytes_with_probe']
assert prior['downloaded_body_bytes']+sum(sizes[n]+4096 for n in files)<30*1024**2
selected={'files':[{'name':n,'bytes':sizes[n]} for n in files],'amendment_sha256':limits.digest(HERE/('AMENDMENT_02.txt' if mode=='formula_provenance' else 'AMENDMENT_01.txt'))}
prefix='FORMULA_PROVENANCE' if mode=='formula_provenance' else 'ADDITIONAL'
(HERE/(prefix+'_SELECTION.json')).write_text(json.dumps(selected,indent=2)+'\n')
mounted=json.loads((ROOT/'submissions/public_best_20261116/run_v1/final_audits/v43_mounted_input_hashes.json').read_text());out=[]
api=KaggleApi();api.authenticate()
with api.build_kaggle_client() as client:
    for name in files:
        rec=limits.specific_download(client,'dmitriigluzdov','casmi26-pubchem-popularity-prior',name,sizes[name]+4096)
        assert rec['file_bytes']==sizes[name]
        m=next(r for r in mounted if r['path'].endswith('/'+limits.DATASET+'/'+name))
        assert m['full'] and m['sha256']==rec['file_sha256'] and m['bytes']==rec['file_bytes']
        out.append(dict(**rec,mounted_full_sha256_match=True))
summary={'status':'metadata_downloaded','files':out,'total_body_bytes_with_probe':prior['downloaded_body_bytes']+sum(r['download_bytes'] for r in out),
         'targets_read':0,'code_executed':False,'resources':{'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,**limits.memory()}}
(HERE/(prefix+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary),flush=True)
