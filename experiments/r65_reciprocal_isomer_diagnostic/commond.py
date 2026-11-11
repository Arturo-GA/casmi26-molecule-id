import sys
from pathlib import Path
D=Path(__file__).resolve().parent
C=D.parent/'r65_trained_prior_control'
sys.path.insert(0,str(C))
from commonc import c,A,B,SEEDS

def state(stage,**kw):
    c.save(D/'state.json',dict(experiment='R65-D',utc=c.utc(),stage=stage,**kw))

def cycle(stage,active=False,**kw):
    p=c.ROOT/'experiments/research_cycle_20261104.json';x=c.read(p)
    x.update(updated_utc=c.utc(),current_experiment='R65-D',active_process=active,
             active_state=str((D/'state.json').relative_to(c.ROOT)),
             coordinator=dict(experiment='R65-D',active=active,single_job_only=True),
             next_action='REVIEW_RECIPROCAL_ISOMER_DIAGNOSTIC_BEFORE_NEW_TRAINING')
    e=next((e for e in x['experiments'] if e['id']=='R65-D'),None)
    if e is None:
        e=dict(id='R65-D',purpose='Frozen reciprocal isomer diagnostic, identical candidates in both directions',training=False,eta_minutes=[30,60]);x['experiments'].append(e)
    e.update(stage=stage,**kw);c.save(p,x)

