"""Read-only exact source inventory; no data download."""
import datetime as dt
import json
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
HERE=Path(__file__).resolve().parent
SOURCES=[('assets','dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets',9),
         ('np','dmitriigluzdov/casmi26-natural-product-knowledge-table',10)]
api=KaggleApi();api.authenticate();out={}
with api.build_kaggle_client() as client:
 for label,ref,version in SOURCES:
  owner,slug=ref.split('/');q=ApiGetDatasetRequest();q.owner_slug=owner;q.dataset_slug=slug
  meta=client.datasets.dataset_api_client.get_dataset(q)
  assert meta.current_version_number==version,'Current changed; need version-specific inventory'
  files=[];token=None
  while True:
   r=api.dataset_list_files(ref,page_token=token,page_size=100)
   files.extend(dict(name=f.name,bytes=f.total_bytes) for f in r.files or [])
   token=r.next_page_token
   if not token:break
  out[label]=dict(dataset=ref,version=version,id=meta.id,license=meta.license_name,
    checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(),files=files)
(HERE/'source_inventory.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
for label,s in out.items():
 print(label,'version',s['version'],'files',len(s['files']))
 for f in s['files']:
  n=f['name'];lower=n.lower()
  if any(x in lower for x in ['meta.pkl','structures.parquet','pool_meta.parquet','train_structs.parquet','natural_products.parquet','candidate_joins.parquet','external_reference_spectra/']) or ('manifest' in lower and f['bytes']<2_000_000):print(json.dumps(f))
