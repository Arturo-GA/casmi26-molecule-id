"""Freeze the reader experiment before fitting; verify deterministic metric fixtures."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe_common import *
import ast,numpy as np
from metrics import average_precision,rank_scores,bootstrap_delta

assert not (HERE/'RUN_FREEZE.json').exists()
assert not (HERE/'models').exists(),'Freeze must precede fitting'
prepared=read(HERE/'prepared.json');extracted=read(HERE/'extracted.json')
assert extracted['prepared_sha256']==sha(HERE/'prepared.json')
assert extracted['model_hashes_unchanged'] and extracted['finite_features']
assert prepared['protocol_sha256']==sha(HERE/'PROTOCOL.txt')
assert prepared['config_sha256']==sha(HERE/'config.json')
assert prepared['prepare_sha256']==sha(HERE/'prepare.py')
assert extracted['code_sha256']==sha(HERE/'extract.py')
pins={**prepared['files'],**extracted['files']}
for name,digest in pins.items():assert sha(HERE/name)==digest,name
for name,digest in prepared['checkpoint_pins'].items():assert sha(R33/name)==digest,name
for name,digest in prepared['code_pins'].items():assert sha(R32/name)==digest,name
assert sha(R33/'control.py')==prepared['control_code_sha256']
for path in HERE.glob('*.py'):ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
np.testing.assert_allclose(average_precision([1,0,1,0],[4,3,2,1]),5/6,rtol=1e-14)
assert average_precision([1,0,1,0],[1,1,1,1])==.5
assert average_precision([1,0,1,0],[4,1,3,2])==1.
np.testing.assert_allclose(average_precision([1,0,1,0],[1,4,2,3]),5/12,rtol=1e-14)
assert average_precision([0,0],[2,1]) is None
np.testing.assert_allclose(rank_scores(np.zeros(3),1),[11/18,1/3,1,2])
np.testing.assert_allclose(rank_scores(np.array([.9,.8,.8]),1),[5/12,0,1,2.5])
np.testing.assert_allclose(rank_scores(np.arange(26.),0),[0,0,0,26])
np.testing.assert_allclose(bootstrap_delta(np.full(5,.125),['a','a','b','c','c'],n=100),[.125,.125])
for path in sorted(HERE.glob('*.py')):pins[path.name]=sha(path)
for name in ['PROTOCOL.txt','config.json','prepared.json','extracted.json']:pins[name]=sha(HERE/name)
result=dict(status='FROZEN_BEFORE_READERS',utc=utc(),files=pins,
    fixture_checks='PASS: AP ties, exact expected rank ties, truncation and clustered constant bootstrap',
    confirmation_access=False,reader_training_started=False,free_disk_gib=disk())
save(HERE/'RUN_FREEZE.json',result)
state('PROBE_FROZEN_PENDING_TRAINING',active_process=False,pid=None)
print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))
