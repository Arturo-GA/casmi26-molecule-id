import sys,ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commonf import *
assert not(R/'RUN_FREEZE.json').exists() and not(R/'STARTED.json').exists()
verify('PREPARED.json')
assert c.read(R/'PREFLIGHT.json')['status']=='PASS_DISCARDED_FIT_UPDATES'
assert c.read(R/'PREFLIGHT.json')['prepared_sha256']==c.sha(R/'PREPARED.json')
assert c.read(R/'PREFLIGHT.json')['cache_freeze_sha256']==c.sha(R/'CACHE_FREEZE.json')
assert c.read(R/'INFERENCE_SMOKE.json')['status']=='PASS'
pins=dict(c.read(R/'PREPARED.json')['files'])
for manifest in ('CACHE_FREEZE.json','INFERENCE_SMOKE.json'):
    x=c.read(R/manifest)
    for n,h in x['source_pins'].items():assert c.sha(c.ROOT/n)==h,n;pins[n]=h
    for n,h in x.get('files',{}).items():assert c.sha(R/n)==h,n;pins[str((R/n).relative_to(c.ROOT))]=h
for p in R.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'),filename=str(p));pins[str(p.relative_to(c.ROOT))]=c.sha(p)
for n in ('PREPARED.json','PREFLIGHT.json','CACHE_FREEZE.json','INFERENCE_SMOKE.json'):pins[str((R/n).relative_to(c.ROOT))]=c.sha(R/n)
c.save(R/'RUN_FREEZE.json',dict(utc=c.utc(),files=pins,endpoint_fixed=True,primary='replay_kd',noninferiority_margin_mrr=.002,
    no_reserve=True,no_new_pair_only_training=True))
print('Frozen before training:',len(pins),'files',flush=True)
