"""Fetch the two explicitly authorized partial R70 v1 reports, by exact path."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
HERE=Path(__file__).resolve().parents[1];out=HERE/'output_v1';out.mkdir(exist_ok=True)
api=KaggleApi();api.authenticate();records={}
for name in ('r70_outputs/r70_analogs.jsonl','r70_outputs/r70_census.json'):
    target=out/name;target.parent.mkdir(exist_ok=True)
    if not target.exists():
        req=ApiDownloadKernelOutputRequest();req.owner_slug='jarturo'
        req.kernel_slug='casmi26-r70-parent-census-cpu';req.version_number=1;req.file_path=name
        with api.build_kaggle_client() as client:
            response=client.kernels.kernels_api_client.download_kernel_output(req)
        if not isinstance(response,requests.Response):response=requests.get(response.url,stream=True,timeout=90)
        response.raise_for_status();data=b''
        with response:
            for chunk in response.iter_content(65536):
                data+=chunk;assert len(data)<=10*1024*1024
        target.write_bytes(data)
    data=target.read_bytes();records[name]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
receipt=dict(utc=datetime.now(timezone.utc).isoformat(),kernel='jarturo/casmi26-r70-parent-census-cpu',
    version=1,files=records,download_scope='EXACT_TWO_PARTIAL_REPORTS',labels_loaded=False)
(out/'PARTIAL_DOWNLOAD_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
