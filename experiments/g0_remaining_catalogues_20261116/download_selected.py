"""Freeze exact paths then download only metadata files from pinned versions."""
import hashlib
import json
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
from check_supplements import find_hash
from kaggle.api.kaggle_api_extended import KaggleApi
DATA=HERE/'data';DATA.mkdir(exist_ok=True)
limits.DATA=DATA;limits.STORAGE_LIMIT=500_000_000;limits.FILE='__no_big_array__'
limits.resource_limits();started=time.process_time()
specs={
 'assets':['MANIFEST.json','casmi26-pubchemlite-cc0-candidate-fingerprints/MANIFEST.json',
 'coconut-casmi26-candidates/coco_meta.pkl','casmi26-pubchemlite-cc0-candidate-fingerprints/pubchemlite_meta.pkl',
 'casmi-chebi-lmsd-structures/bio_meta.pkl','casmi-chebi-lmsd-structures/bio_structures.parquet',
 'casmi26-v2-pool/pool_meta.parquet','casmi26-v2-pool/train_structs.parquet'],
 'np':['MANIFEST_20261019.json','MANIFEST_20261019_2.json','MANIFEST_20261020.json',
 'external_reference_spectra/INTEGRATION.json','external_reference_spectra/SOURCE_MANIFESTS.json',
 'natural_products.parquet','candidate_joins.parquet','external_reference_spectra/external_structure_coverage.parquet',
 'external_reference_spectra/external_scorer_sid_links.parquet','external_reference_spectra/external_record_quality.parquet',
 'external_reference_spectra/external_candidate_additions.parquet']}
inventory=json.loads((HERE/'source_inventory.json').read_text());selection=[]
for label,names in specs.items():
 source=inventory[label];files={f['name']:f['bytes'] for f in source['files']}
 for name in names:selection.append(dict(label=label,dataset=source['dataset'],version=source['version'],file_name=name,bytes=files[name]))
assert sum(f['bytes'] for f in selection)*2<500_000_000
manifest=dict(created_utc=limits.utc(),files=selection,uncompressed_bytes=sum(f['bytes'] for f in selection),
 cap_bytes=500_000_000,protocol_sha256=limits.digest(HERE/'PROTOCOL.txt'),inventory_sha256=limits.digest(HERE/'source_inventory.json'))
path=HERE/'selection_manifest.json'
assert not path.exists(),'Preserve selection freeze'
path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
api=KaggleApi();api.authenticate();receipts=[]
with api.build_kaggle_client() as client:
 for s in selection:
  limits.DATA=DATA/s['label'];limits.DATA.mkdir(exist_ok=True)
  limits.DATASET=s['dataset'];limits.VERSION=s['version']
  owner,slug=s['dataset'].split('/')
  rec=limits.specific_download(client,owner,slug,s['file_name'],s['bytes']+4096)
  assert rec['file_bytes']==s['bytes']
  receipts.append(dict(label=s['label'],**rec))
  assert sum(p.stat().st_size for p in DATA.rglob('*') if p.is_file())<=500_000_000
  assert time.process_time()-started<=600
  print(json.dumps(dict(stage='downloaded',label=s['label'],name=s['file_name'],bytes=rec['file_bytes'])),flush=True)
  (HERE/'download_receipts.json').write_text(json.dumps(receipts,indent=2)+'\n',encoding='utf-8')
for r in receipts:
 published=set()
 for p in (DATA/r['label']).rglob('*.json'):
  if p.name.endswith('.download.json'):continue
  published.update(find_hash(json.loads(p.read_text(encoding='utf-8')),r['file_name']))
  published.update(find_hash(json.loads(p.read_text(encoding='utf-8')),Path(r['file_name']).name))
 r['published_expected_sha256']=sorted(published)
 r['published_hash_verified']=bool(published) and r['file_sha256'] in published
 if published:assert r['published_hash_verified'],'Published manifest hash mismatch'
(HERE/'download_receipts.json').write_text(json.dumps(receipts,indent=2)+'\n',encoding='utf-8')
summary=dict(status='downloaded_exact_metadata',files=len(receipts),bytes=manifest['uncompressed_bytes'],
 storage_bytes=sum(p.stat().st_size for p in DATA.rglob('*') if p.is_file()),
 published_hash_verified=sum(r['published_hash_verified'] for r in receipts),resources=limits.memory(),cpu_seconds=time.process_time()-started)
(HERE/'download_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
print(json.dumps(summary),flush=True)
