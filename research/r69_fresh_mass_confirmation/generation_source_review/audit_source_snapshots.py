"""Hash text-only public-source snapshots; never import or execute their code."""
from pathlib import Path
import hashlib,json
from datetime import datetime,timezone

root=Path(__file__).resolve().parent
records=[]
for p in sorted(root.glob('reproduction__*')):
    data=p.read_bytes()
    # apply_patch text snapshots add one trailing newline to fetched contents.
    fetched=data[:-1] if data.endswith(b'\n') else data
    records.append({'file':p.name,'snapshot_bytes':len(data),'snapshot_sha256':hashlib.sha256(data).hexdigest(),'fetched_text_bytes':len(fetched),'fetched_text_sha256':hashlib.sha256(fetched).hexdigest(),'normalization':'remove exactly one apply_patch-added trailing LF; no other normalization'})
original=next(x for x in records if x['file'].endswith('__make_ranker3.py'))
assert original['fetched_text_bytes']==4859
assert original['fetched_text_sha256']=='e94e41a384ee78c027d8c9f3918708aa2d4a94b1eae8fee00c9a7bc5fa427532'
out={'checked_utc':datetime.now(timezone.utc).isoformat(),'kind':'read_only_public_text_snapshot_audit','source_code_executed':False,'numerical_arrays_loaded':False,'checkpoints_loaded':False,'original_make_ranker3_source_pin':'PASS','records':records}
(root/'SOURCE_SNAPSHOTS.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print('PASS original make_ranker3 source pin; text snapshots:',len(records))
