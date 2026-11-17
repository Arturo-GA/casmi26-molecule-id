"""Verify downloaded files against the actual existing-run mounted receipt."""
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
from check_supplements import find_hash
receipt_path=ROOT/'submissions/public_best_20261116/run_v1/final_audits/v43_mounted_input_hashes.json'
mounted=json.loads(receipt_path.read_text());receipts=json.loads((HERE/'download_receipts.json').read_text());out=[]
for r in receipts:
 path=HERE/'data'/r['label']/r['file_name'];assert limits.digest(path)==r['file_sha256']
 matches=[x for x in mounted if x['path'].endswith('/'+r['dataset']+'/'+r['file_name'])];assert len(matches)==1
 m=matches[0];assert m['bytes']==r['file_bytes']
 if m['full']:actual=r['file_sha256'];expected=m['sha256'];kind='full_sha256'
 else:
  h=hashlib.sha256()
  with path.open('rb') as f:h.update(f.read(4<<20));f.seek(-(4<<20),2);h.update(f.read(4<<20))
  actual=h.hexdigest();expected=m['sha256_head_tail'];kind='head_tail_4MiB_sha256'
 assert actual==expected,'Actual base mount mismatch'
 old=set()
 if Path(r['file_name']).name!='MANIFEST.json':
  for p in (HERE/'data'/r['label']).rglob('*.json'):
   if p.name.endswith('.download.json'):continue
   value=json.loads(p.read_text(encoding='utf-8'));old.update(find_hash(value,r['file_name']))
   old.update(find_hash(value,Path(r['file_name']).name))
 out.append(dict(**r,mount_hash_type=kind,mount_hash_verified=True,mount_expected_hash=expected,
   published_hash_status='unavailable_or_ambiguous' if not old else ('matched' if r['file_sha256'] in old else 'dated_manifest_differs'),
   published_expected_sha256=sorted(old)))
result=dict(status='actual_mount_provenance_verified',files=out,mounted_receipt_sha256=limits.digest(receipt_path),
 selection_sha256=limits.digest(HERE/'selection_manifest.json'),amendment_sha256=limits.digest(HERE/'TECHNICAL_AMENDMENT_01.txt'),
 complete_mount_hashes=sum(r['mount_hash_type']=='full_sha256' for r in out),
 head_tail_mount_hashes=sum(r['mount_hash_type']!='full_sha256' for r in out),
 dated_manifest_differences=sum(r['published_hash_status']=='dated_manifest_differs' for r in out),
 total_downloaded_file_bytes=sum(r['file_bytes'] for r in out),
 actual_storage_bytes=sum(p.stat().st_size for p in (HERE/'data').rglob('*') if p.is_file()),
 historical_scored_run_equivalence=False)
assert result['actual_storage_bytes']<500_000_000
(HERE/'PROVENANCE_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
(HERE/'DOWNLOAD_ATTEMPT_01.json').write_text(json.dumps(dict(status='stopped_before_census',error='published_manifest_assertion',
 resolution='TECHNICAL_AMENDMENT_01.txt; actual mount receipt parity verified; no redownload'),indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='files'}),flush=True)
