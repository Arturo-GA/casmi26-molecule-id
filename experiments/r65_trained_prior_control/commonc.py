"""R65-C shares frozen R65-A contracts, never their mutable run state."""
import sys
from pathlib import Path
C = Path(__file__).resolve().parent
A = C.parent / 'r65_local_evidence_pilot'
B = C.parent / 'r65_frozen_outer_control'
sys.path.insert(0, str(A))
import common65 as c

SEEDS = (65065, 65066, 65067)
NEW_ARMS = ('prior_65065', 'query_65066', 'prior_65066', 'query_65067', 'prior_65067')
ARMS = ('query_65065',) + NEW_ARMS

def state(stage, **kw):
    c.save(C / 'state.json', dict(experiment='R65-C', utc=c.utc(), stage=stage, **kw))

def verify(which='PREPARED.json'):
    for name, expected in c.read(C / which)['files'].items():
        assert c.sha(c.ROOT / name) == expected, name

def update_cycle(stage, active=False, **kw):
    path = c.ROOT / 'experiments/research_cycle_20261104.json'
    cycle = c.read(path)
    cycle.update(updated_utc=c.utc(), current_experiment='R65-C', active_process=active,
                 active_state=str((C/'state.json').relative_to(c.ROOT)),
                 coordinator=dict(experiment='R65-C', active=active, single_job_only=True))
    record = next((e for e in cycle['experiments'] if e['id'] == 'R65-C'), None)
    if record is None:
        record = dict(id='R65-C', purpose='Matched trained structure-only prior versus query-conditioned head, three paired initializations', local_gpu=True)
        cycle['experiments'].append(record)
    record.update(stage=stage, **kw)
    cycle['next_action'] = 'AUDIT_R65C_BEFORE_NEW_ARCHITECTURE_OR_SUBMISSION'
    c.save(path, cycle)

