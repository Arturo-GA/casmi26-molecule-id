"""R65-F state is isolated from the frozen R65-E comparator."""
import sys
from pathlib import Path
R=Path(__file__).resolve().parent
E=R.parent/'r65_balanced_isomer_pilot'
sys.path.insert(0,str(E))
from commone import c,A,B,C,D
NEW_ARMS=('replay','replay_kd')
ARMS=('pair_only',)+NEW_ARMS

def state(stage,**kw):c.save(R/'state.json',dict(experiment='R65-F',utc=c.utc(),stage=stage,**kw))

def cycle(stage,active=False,**kw):
    p=c.ROOT/'experiments/research_cycle_20261104.json';x=c.read(p)
    item=next((v for v in x['experiments'] if v['id']=='R65-F'),None)
    if item is None:
        item=dict(id='R65-F',purpose='Broad FIT replay and teacher ranking preservation, matched pair stream; R65-E pair-only control reused');x['experiments'].append(item)
    item.update(stage=stage,**kw)
    x.update(updated_utc=c.utc(),current_experiment='R65-F',active_process=active,active_state=str((R/'state.json').relative_to(c.ROOT)),
             coordinator=dict(experiment='R65-F',active=active,single_job_only=True),automation_status='PAUSED',
             next_action='AUDIT_R65F_REPLAY_AND_KNOWLEDGE_PRESERVATION')
    c.save(p,x)

def verify(name='RUN_FREEZE.json'):
    for n,h in c.read(R/name)['files'].items():assert c.sha(c.ROOT/n)==h,n
