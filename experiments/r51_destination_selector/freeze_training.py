import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r51_common import *
assert read(HERE/'PREFLIGHT.json')['status']=='PREFLIGHT_PASS'
assert not (HERE/'TRAINING_FREEZE.json').exists()
for p,h in read(HERE/'INPUT_FREEZE.json')['files'].items():assert sha(ROOT/p)==h,p
for p,h in read(HERE/'TRAINING_CACHE_READY.json')['files'].items():assert sha(HERE/p)==h,p
paths=list(HERE.glob('*.py'))+list(HERE.glob('*.ps1'))+[HERE/'PROTOCOL.txt',HERE/'PREFLIGHT.json',HERE/'INPUT_FREEZE.json',HERE/'PUBLIC_CACHE_READY.json',HERE/'TRAINING_CACHE_READY.json',R46/'panel.py',R46/'selector_model.py',R46/'common.py',R49/'r49_common.py']
paths += [HERE/p for p in read(HERE/'TRAINING_CACHE_READY.json')['files']]
save(HERE/'TRAINING_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in paths},B_used_for_selection=False,outer_used_for_selection=False,sealed_read=False))
log('TRAINING_FROZEN',files=len(paths))
