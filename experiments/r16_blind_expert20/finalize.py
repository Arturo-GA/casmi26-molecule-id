import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for phase in ('A','B'):assert sha(HERE/f'predictions_{phase}.json')==read(HERE/f'freeze_{phase}.json')['predictions_sha256']
assert read(HERE/'audit.json')['status']=='PASS' and read(HERE/'report_qa.json')['status']=='PASS'
now=datetime.now(timezone.utc).isoformat()
state=dict(status='COMPLETE_AUDITED',utc=now,experiment='R16 blind20',primary='R13_8601',n=20,top1_A=12,top1_B=11,top3_B=19,
    new_training=False,new_kaggle_runs=0,new_submissions=0,public_report_published=False,local_gpu_work_finished=True,
    next_step='Proposal only: new independent validation on >=200 molecules against full community baseline; no new run launched.',
    report='REPORT.html',artifact_sha256={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.is_file() and p.suffix in ('.json','.txt','.html') and p.name!='state.json'})
(HERE/'state.json').write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding='utf-8')
status=ROOT/'experiments/STATUS.txt';text=status.read_text(encoding='utf-8')
if 'R16 BLIND20 COMPLETE_AUDITED' not in text:
    with status.open('a',encoding='utf-8') as f:f.write(f'\n\n{now} R16 BLIND20 COMPLETE_AUDITED: explicit user go;20new ambiguous molecules/50spectra/412candidates,labels revealed ONLY afterA/B frozen. A12/20top1,15/20top3,MRR.7225; B11/20top1,19/20top3,MRR.730556. FrozenR13seed8601primary2/20,otherseeds10/20and7/20;3seedRRF5/20;untrainedcoverage9/20. A-coverage3corrections0damage,one correction(B19)arbitrary-IDtie;BdamagedB19. Highconfidence7/7isNOTcalibrated. All20truthsinpools,noforcedinclusion;notdenovo/notMIDX0.479/notLB. Encodercontrols24exact,8192physicalCPU/GPUchecks,7030independentrank/peakchecksPASS;frozenpredictionsunchanged. LocalGPUinferencefinished,peak.189GiB,physical15.75s+inference19.55s,CPU1thread. No training/newKaggle/submission/GitHub/automation/sitepublication;R10separate. Detailed20caseHTMLwith45structures andpre/postblindrationales at experiments/r16_blind_expert20/REPORT.html;desktop/mobileQAPASS. Next>=200freshcases/fullcommunitybase isproposalonly.\n')
print(json.dumps({k:v for k,v in state.items() if k!='artifact_sha256'},ensure_ascii=False))
