import sys,ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commone import *

assert not(E/'RUN_FREEZE.json').exists() and not(E/'STARTED.json').exists()
assert c.read(E/'PREFLIGHT.json')['status']=='PASS_DISCARDED_FIT_UPDATES'
assert c.read(E/'PREFLIGHT.json')['prepared_sha256']==c.sha(E/'PREPARED.json')
assert c.read(E/'INFERENCE_SMOKE.json')['status']=='PASS'
pins=dict(c.read(E/'PREPARED.json')['files'])
cache=c.read(E/'CACHE_FREEZE.json');pins.update(cache['source_pins'])
for n,h in cache['files'].items():pins[str((E/n).relative_to(c.ROOT))]=h
for n,h in pins.items():assert c.sha(c.ROOT/n)==h,n
for p in E.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'),filename=str(p));pins[str(p.relative_to(c.ROOT))]=c.sha(p)
for n in ('PREPARED.json','CACHE_FREEZE.json','PREFLIGHT.json','INFERENCE_SMOKE.json'):pins[str((E/n).relative_to(c.ROOT))]=c.sha(E/n)
c.save(E/'RUN_FREEZE.json',dict(utc=c.utc(),files=pins,epochs=3,endpoint_fixed=True,no_reserve=True,head_seed_fixed=65065))
print('R65-E frozen:',len(pins),'sources and inputs.')
