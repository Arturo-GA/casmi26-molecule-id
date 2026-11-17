"""Select only audit JSON and final submission from an already completed run."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

HERE=Path(__file__).resolve().parent
OUT=HERE/'final_audits';OUT.mkdir(exist_ok=True)
NAMES={'base_final_audit.json','base_model_audit.json','execution_receipt.json','v43_execution_receipt.json',
 'v43_mounted_input_hashes.json','submission.csv','merge_report.json','neural_submission_report.json',
 'apex_extlib_audit.json','spectral_parallax_report.json','v8_report.json','run_manifest.json'}
api=KaggleApi();api.authenticate();token=None;inventory=[];receipts=[];total=0
with api.build_kaggle_client() as client:
 while True:
  q=ApiListKernelSessionOutputRequest();q.user_name='jarturo';q.kernel_slug='casmi26-public-0-492-base-full-visible-audit'
  api._set_paging(q,100,token)
  response=client.kernels.kernels_api_client.list_kernel_session_output(q)
  for f in response.files or []:
   name=f.file_name;inventory.append(name)
   if Path(name).name not in NAMES:continue
   target=(OUT/name).resolve();assert target.is_relative_to(OUT.resolve());target.parent.mkdir(parents=True,exist_ok=True)
   assert not target.exists(),'Preserve existing audit download'
   h=hashlib.sha256();n=0
   with requests.get(f.url,stream=True,timeout=(15,45)) as r:
    r.raise_for_status();content_length=int(r.headers.get('Content-Length','0') or 0)
    assert content_length<20_000_000
    with target.open('wb') as out:
     for b in r.iter_content(1<<20):
      n+=len(b);total+=len(b);assert n<=20_000_000 and total<=60_000_000
      out.write(b);h.update(b)
   receipts.append(dict(path=name,bytes=n,sha256=h.hexdigest()))
  token=response.next_page_token
  if not token:break
receipt=dict(checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(),kernel_version_expected=1,
 downloaded=receipts,total_bytes=total,allowed_basenames=sorted(NAMES),models_downloaded=False)
(HERE/'final_audit_downloads.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
(HERE/'final_output_paths.json').write_text(json.dumps(inventory,indent=2)+'\n',encoding='utf-8')
print(json.dumps(receipt),flush=True)
