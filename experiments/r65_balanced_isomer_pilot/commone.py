import sys
from pathlib import Path
E=Path(__file__).resolve().parent
C=E.parent/'r65_trained_prior_control';D=E.parent/'r65_reciprocal_isomer_diagnostic'
sys.path.insert(0,str(C))
from commonc import c,A,B
ARMS=('ordinary','pair_frozen','pair_unfrozen')

def state(stage,**kw):c.save(E/'state.json',dict(experiment='R65-E',utc=c.utc(),stage=stage,**kw))

def cycle(stage,active=False,**kw):
    p=c.ROOT/'experiments/research_cycle_20261104.json';x=c.read(p)
    x.update(updated_utc=c.utc(),current_experiment='R65-E',active_process=active,
        active_state=str((E/'state.json').relative_to(c.ROOT)),coordinator=dict(experiment='R65-E',active=active,single_job_only=True),
        next_action='AUDIT_BALANCED_ISOMER_AND_LAST_GLOBAL_LAYER_PILOT')
    item=next((i for i in x['experiments'] if i['id']=='R65-E'),None)
    if item is None:
        item=dict(id='R65-E',purpose='FIT reciprocal isomer pilot, matched frozen versus last-layer learning and ordinary ranking control');x['experiments'].append(item)
    item.update(stage=stage,**kw);c.save(p,x)

