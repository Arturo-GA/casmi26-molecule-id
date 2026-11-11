"""Record verified remote launch. Does not launch, poll, train or submit."""
from pathlib import Path
from datetime import datetime,timezone
import json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
assert not (HERE/'state.json').exists(),'Reconcile existing state, do not append duplicate launch'
assert 'Kernel version 1 successfully pushed' in (HERE/'push.log').read_text(encoding='utf-8-sig')
assert 'KernelWorkerStatus.RUNNING' in (HERE/'last_status.log').read_text(encoding='utf-8-sig')
now=datetime.now(timezone.utc).isoformat();build=read(HERE/'BUILD.json')
state=dict(experiment='R66',stage='REMOTE_RUNNING',utc=now,kernel='jarturo/casmi26-r66-rare-external-0480',version=1,
    panel_version=2,n_queries=64,n_spectra=87,source_and_weights_unchanged=True,local_worker=False,remote_running=True,
    active_process=False,estimated_minutes=[60,120],manifest_sha256=build['manifest_sha256'],
    next_action='Curator validates runtime then selects opaque failures and correct controls; analyst must not read curator_private or baseline rankings',
    labels_uploaded=False,sealed_reserves_opened=False,new_submission=False,training=False,reminders='PAUSED')
save(HERE/'state.json',state);save(HERE/'push_receipt.json',dict(utc=now,url='https://www.kaggle.com/code/'+state['kernel'],versionNumber=1,verified_status='RUNNING',evidence=['push.log','last_status.log'],new_submission=False))
ledger=read(ROOT/'experiments/research_cycle_20261104.json')
ledger.update(updated_utc=now,current_experiment='R66',active_process=False,remote_running=True,
    active_state='experiments/r66_rare_external_baseline/state.json',next_action=state['next_action'],
    latest_user_request='Arturo requests blind elimination analysis on failures of .480; rejects saturated bridge96 and asks rarer molecules',
    last_monitor=dict(utc=now,experiment='R66',stage='REMOTE_RUNNING',new_submission=False,new_remote_compute=True),
    coordinator=dict(experiment='R66',active=False,single_job_only=True))
ledger['experiments'].append(dict(id='R66',stage='REMOTE_RUNNING',purpose='Full .480 on rarity-enriched external panel before blind evidence case study',kernel=state['kernel'],version=1,panel_version=2,queries=64,eta_minutes=[60,120],training=False))
ledger['last_kaggle_reconciliation']=dict(recorded_utc=now,R61_bridge96_v1='COMPLETE',R66_external64_v1='RUNNING',new_submission=False)
ledger['kaggle_resources'].update(active_gpu_kernel=state['kernel'],active_gpu_version=1,last_verified_utc=now)
save(ROOT/'experiments/research_cycle_20261104.json',ledger)
with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:
 f.write(f'\n\n{now} R66 REMOTE_RUNNING verified Kaggle v1 jarturo/casmi26-r66-rare-external-0480. Arturo rejected saturated bridge96; initial8casepilot SUSPENDED BEFORE EVALUATION/ANSWER REVEAL. New panel v2 frozen64external/87Orbitrap:32lowrepresentation+32matchedcontrols; no documented train/neural/MSG/knownreference alias overlap, no old prediction selection. Salt/complexNaMgFe3replaced before predictions;v1 archived. Source0480/weights unchanged, libraries unmasked, labels absent. ETA60-120min, no training/submission/reserve/reminder. Upload CLI forward-slash Windows path failed before creation; reconciled empty owner listing, corrected absolute path, datasetready. One remote job, no local coordinator. Curator-only answers; root must freeze top25 before unblinding.\n')
print('R66 RUNNING recorded; remote inference only, no labels revealed.')
