import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r34_common import *
import ast

assert not (HERE/'RUN_FREEZE.json').exists();assert not (HERE/'models').exists()
prepared=read(HERE/'prepared.json');smoke=read(HERE/'checks/smoke.json');audit=read(HERE/'checks/input_audit.json');evaluation=read(HERE/'checks/evaluation_preflight.json')
assert smoke['status']=='PASS_R34_GPU_PREFLIGHT' and audit['status']=='PASS_R34_INPUT_AUDIT'
assert evaluation['status']=='PASS_R34_EVALUATION_PREFLIGHT'
assert smoke['runtime_sha256']==sha(HERE/'runtime.py') and smoke['code_sha256']==sha(HERE/'smoke.py')
assert smoke['config_sha256']==sha(HERE/'config.json') and smoke['prepared_sha256']==sha(HERE/'prepared.json')
assert prepared['protocol_sha256']==sha(HERE/'PROTOCOL.txt') and prepared['prepare_sha256']==sha(HERE/'prepare.py')
assert evaluation['evaluation_code_sha256']==sha(HERE/'evaluation.py') and evaluation['preflight_code_sha256']==sha(HERE/'evaluation_preflight.py')
pins=dict(prepared['files']);sources=dict(prepared['source_pins'])
for name in ['metrics.py','inputs/development_permutation.npy','inputs/development_swappable.npy','inputs/identities.npy','inputs/split.npy']:
    path=PROBE/name;sources[path.relative_to(ROOT).as_posix()]=sha(path)
for name,digest in pins.items():assert sha(HERE/name)==digest,name
for name,digest in sources.items():assert sha(ROOT/name)==digest,name
for path in HERE.glob('*.py'):
    ast.parse(path.read_text(encoding='utf-8'),filename=str(path));pins[path.name]=sha(path)
for name in ['launch.ps1','config.json','PROTOCOL.txt','prepared.json','checks/input_audit.json','checks/smoke.json','checks/evaluation_preflight.json']:
    pins[name]=sha(HERE/name)
result=dict(status='READY_TO_START_R34',utc=utc(),files=pins,source_pins=sources,
    expected_fit_identities=prepared['fit_identities'],expected_steps=prepared['total_steps'],expected_presentations_per_arm=prepared['view_presentations'],
    projected_compute_hours=smoke['projected_training_hours'],execution_estimate_hours=[8,10],cpu_threads=1,gpu_cap_gib=6,
    technical_weights_discarded=True,source_checkpoints_are_R33_initial_and_best=True,confirmation_access=False,free_disk_gib=disk())
save(HERE/'RUN_FREEZE.json',result);state('READY_TO_START',active_process=False,pid=None,main_training_started=False,freeze_sha256=sha(HERE/'RUN_FREEZE.json'))
print(json.dumps({k:v for k,v in result.items() if k not in ['files','source_pins']},indent=2))
