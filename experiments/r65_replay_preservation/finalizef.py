"""Record the audited result; no successor, reminder or submission launch."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commonf import *
assert c.read(R/'REVIEW_AUDIT.json')['status']=='PASS_WEIGHTS_RECEIPTS_METRICS_AND_COUNTERFACTUAL'
assert c.read(R/'state.json')['stage']=='COMPLETE_REVIEWED'
result=c.read(R/'RESULTS.json');t=c.utc();p=c.ROOT/'experiments/research_cycle_20261104.json';x=c.read(p)
record=next(v for v in x['experiments'] if v['id']=='R65-F')
record.update(stage='COMPLETE_REVIEWED_NO_INCREMENT',scientific_status=result['decision'],
    training_seconds=c.read(R/'TRAINING_COMPLETE.json')['seconds'],inference_seconds=c.read(R/'SCORE_FREEZE.json')['seconds'],
    report='experiments/r65_replay_preservation/REVIEWED_RESULTS.txt',review='experiments/r65_replay_preservation/REVIEW_AUDIT.json',
    next_step_launched=False,summary='General replay and teacher KL recover most E regression; primary NI and isomer increment not established',
    pair_only_reused=True,new_submission=False)
previous=next(v for v in x['experiments'] if v['id']=='R65-E');previous.update(next_step_launched=True,successor_experiment='R65-F')
x.update(updated_utc=t,active_process=False,coordinator=dict(experiment='R65-F',active=False,single_job_only=True),
    next_action='R65G_DESIGN_READY_NOT_LAUNCHED: matched local-versus-global trainable-layer pilot, resource preflight first',
    next_design='docs/SIGUIENTE_PILOTO_R65G_20261105.txt',automation_status='PAUSED',
    latest_user_request='Sigue con el siguiente experimento',
    last_monitor=dict(utc=t,experiment='R65-F',stage='COMPLETE_REVIEWED_NO_INCREMENT',new_submission=False,new_remote_compute=False),
    last_kaggle_reconciliation=dict(recorded_utc=t,R61_bridge96_v1='COMPLETE',checked_in_current_turn=True,check_scope='R65-F preparation',new_submission=False))
c.save(p,x)
state('COMPLETE_REVIEWED_NO_INCREMENT',active_process=False,results='RESULTS.json',report='REVIEWED_RESULTS.txt',
    scientific_status=result['decision'],next_step_launched=False)
with (c.ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:
    f.write('\n\n'+t+' R65-F REVIEW PASS:26112ranking+50985pairrows, replay baseline/raw exactly0; weights/teacher/control hashes PASS. OuterMRR initial.423191,P.401523,M.413010,K.422537. M-P +.011488CI[.004719,.018062];K-M +.009527CI[.005475,.013812];K-initial -.000653CI[-.005426,.004347], predeclared NI margin.002 NOT passed. Primary1728pairs K-initial +.004015CI[-.010683,.019159]; close20 K2 vs initial3. External/full0480 increment NOT established. New arms1152steps/79.125s; inference446.343s; P reused not retrained; maxTorch.270GiB. No reserve/submission/Kaggle job; workers complete; remindersPAUSED. R65G local-layer versus global control design saved NOT launched. Report experiments/r65_replay_preservation/REVIEWED_RESULTS.txt.\n')
print('R65-F finalized; R65-G design only',flush=True)
