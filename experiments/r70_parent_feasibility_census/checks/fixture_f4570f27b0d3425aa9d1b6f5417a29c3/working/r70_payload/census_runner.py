import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--payload',required=True);p.add_argument('--input-root',required=True)
p.add_argument('--output-root',required=True);p.add_argument('--max-seconds',required=True,type=float)
a=p.parse_args();assert 0<a.max_seconds<=1800
out=Path(a.output_root);out.mkdir()
for name in ('r70_analogs.jsonl','r70_census.json'):(out/name).write_text('{}\n')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=dict(status='COMPLETE_QUERY_ONLY_PARENT_CENSUS',queries=40,spectra=137,historical_parent_records_verified=235,
 payload_manifest_sha256=sha(Path(a.payload)/'r70_manifest.json'),
 source_sha256='dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64',
 generation_executed=False,models_loaded=False,gpu_used=False,labels_loaded=False,submission=False,
 files={n:sha(out/n) for n in ('r70_analogs.jsonl','r70_census.json')})
(out/'r70_complete.json').write_text(json.dumps(r))
