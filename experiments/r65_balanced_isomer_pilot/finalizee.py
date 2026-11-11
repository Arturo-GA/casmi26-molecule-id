"""Record audited outcome and a next design, without launching another job."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commone import *
assert c.read(E/'REVIEW_AUDIT.json')['status']=='PASS_WEIGHTS_RECEIPTS_METRICS_AND_COUNTERFACTUAL'
assert c.read(E/'state.json')['stage']=='COMPLETE_REVIEWED'
result=c.read(E/'RESULTS.json');t=c.utc()
p=c.ROOT/'experiments/research_cycle_20261104.json';x=c.read(p)
item=next(v for v in x['experiments'] if v['id']=='R65-E')
incident=item.pop('error',None)
item.update(stage='COMPLETE_REVIEWED_NEGATIVE',scientific_status=result['decision'],
    training_repeated=False,training_seconds=c.read(E/'TRAINING_COMPLETE.json')['seconds'],
    repaired_inference_seconds=c.read(E/'SCORE_FREEZE.json')['seconds'],
    review='experiments/r65_balanced_isomer_pilot/REVIEW_AUDIT.json',
    report='experiments/r65_balanced_isomer_pilot/REVIEWED_RESULTS.txt',next_step_launched=False,
    inference_incident=dict(error=incident,repaired=True,method='All arms recomputed with training math backend; historical route replayed under original tolerances',
                            freeze='experiments/r65_balanced_isomer_pilot/REPAIR_FREEZE.json'))
x.update(updated_utc=t,active_process=False,coordinator=dict(experiment='R65-E',active=False,single_job_only=True),
    next_action='R65F_DESIGN_READY_NOT_LAUNCHED: test broad FIT replay and preserve learned rankings before more encoder capacity',
    next_design='docs/SIGUIENTE_PILOTO_R65F_20261105.txt',automation_status='PAUSED',
    last_monitor=dict(utc=t,experiment='R65-E',stage='COMPLETE_REVIEWED_NEGATIVE',new_submission=False,new_remote_compute=False))
c.save(p,x)
state('COMPLETE_REVIEWED_NEGATIVE',active_process=False,results='RESULTS.json',report='REVIEWED_RESULTS.txt',
      scientific_status=result['decision'],training_repeated=False,next_step_launched=False)
with (c.ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:
    f.write('\n\n'+t+' R65-E REVIEW PASS, NEGATIVE: 1152steps/1536FITpairs, all3heads learned but regressed vs Q65065. Outer4096 initialMRR.423191,O.380292,F.400293,U.401523; U-initial -.021668 CI[-.027986,-.015305]; U-F +.001230 CI[-.001777,.004096]. Primary1728pairs U-F bothcorrectCI crosses0; close20 initial3/20, allnew2/20. External/full0480 increment NOT established. Inference-only backend repair: original route replay1.14e-5encoder/0head/raw; same-math arms;26112ranking+50985pairrows audited. No retraining, reserve, submission or newKagglejob. Local workers complete; remindersPAUSED. R65F broad FIT replay/head-preservation design saved, NOT launched. Report experiments/r65_balanced_isomer_pilot/REVIEWED_RESULTS.txt.\n')
print('R65-E finalized; no new launch or submission',flush=True)
