"""One bounded R61-C coordinator: poll, download, audit/evaluate; no GPU relaunch."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
import hashlib,json,re,shutil,subprocess,sys,time,traceback
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
REF='jarturo/casmi26-r61-masked-bridge96'
NAMES=['r61_complete.json','r61_failure.json','r61_full_base.log','r61_remote_preflight.json',
       'r61_runtime_integrity.json','r61_baseline_0480_masked.csv','r61_candidate_context.json',
       'neural_candidate_features.parquet','neural_public.parquet','neural_ours.parquet',
       'r61_reference_main.json','r61_reference_engine2.json','v43_execution_receipt.json',
       'frozen_candidate_evidence.parquet','effective_query_spectra.parquet','outsider_evidence.parquet',
       'outsider_neural_features.parquet','e004_candidate_inputs.json','submission_baseline0465.csv',
       'v43_mounted_input_hashes.json','submission_pipeline.log','submission_neural.log',
       'outsiders.log','outsiders_neural.log','merge_report.json','spectral_parallax_report.json']
PATTERN='^(?:'+'|'.join(re.escape(s) for s in NAMES)+')$'
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    tmp=p.with_name(p.name+'.monitor.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8');os.replace(tmp,p)
def state(stage,active,**kw):
    s=dict(experiment='R61-C',stage=stage,utc=utc(),active_process=active,coordinator_pid=os.getpid(),
           kernel=REF,kernel_version=1,**kw);save(HERE/'state.json',s)
    p=ROOT/'experiments/research_cycle_20261104.json';c=read(p)
    if c.get('current_experiment')!='R61':return
    c.update(updated_utc=utc(),active_process=active,active_state='experiments/r61_full_base_bridge96/state.json')
    c['coordinator']=dict(experiment='R61-C',script='experiments/r61_full_base_bridge96/monitor.py',
                          pid=os.getpid(),active=active,single_job_only=True,no_submissions=True)
    for e in c['experiments']:
        if e['id']=='R61':e.update(stage=stage,eta_minutes=[120,180])
    c['next_action']=kw.get('next_action','MONITOR_AUDIT_AND_EVALUATE_FIXED_BRIDGE96')
    if not active:c['kaggle_resources']['active_gpu_kernel']=None
    save(p,c)
def main():
    freeze=read(HERE/'POSTPROCESS_FREEZE.json')
    for name,h in freeze['files'].items():assert sha(HERE/name)==h,name
    assert not re.search(PATTERN,'work/spec_mz.npy')
    if '--check' in sys.argv:
        print('PASS bounded coordinator: exact postprocess code, small-output allowlist, no launch/submission');return
    with (HERE/'monitor.lock').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),utc=utc()),f)
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    api=KaggleApi();api.authenticate();deadline=time.monotonic()+4.5*3600;previous=None
    state('BRIDGE96_REMOTE_ACTIVE',True)
    while time.monotonic()<deadline:
        try:
            req=ApiGetKernelRequest();req.user_name,req.kernel_slug=REF.split('/')
            with api.build_kaggle_client() as client:version=client.kernels.kernels_api_client.get_kernel(req).metadata.current_version_number
            assert version==1,'Remote version changed; stop this coordinator'
            remote=api.kernels_status(REF).status.name
        except AssertionError:raise
        except Exception as exc:
            save(HERE/'last_network_failure.json',dict(utc=utc(),error_type=type(exc).__name__))
            time.sleep(60);continue
        save(HERE/'last_poll.json',dict(utc=utc(),version=1,status=remote))
        if remote!=previous:print(utc(),remote,flush=True);previous=remote
        if remote in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'):break
        assert remote in ('QUEUED','RUNNING','CANCEL_REQUESTED'),remote
        time.sleep(60)
    else:raise TimeoutError('Bounded monitor deadline; no new GPU launch')
    assert shutil.disk_usage(ROOT).free>=20*(1<<30)
    out=HERE/'output';out.mkdir(exist_ok=False)
    api.kernels_output(REF,str(out),file_pattern=PATTERN,quiet=True,page_size=200)
    save(HERE/'REMOTE_RECEIPT.json',dict(utc=utc(),status=remote,version=1,
        files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in out.iterdir() if p.is_file()}))
    if remote!='COMPLETE':
        state('BRIDGE96_REMOTE_FAILED_DIAGNOSTICS_SAVED',False,remote_status=remote);return
    if read(ROOT/'experiments/research_cycle_20261104.json')['user_control']['new_experiments_paused']:
        state('BRIDGE96_DOWNLOADED_USER_PAUSED',False);return
    state('BRIDGE96_AUDITING_AND_DIAGNOSING_CPU1',True,remote_status=remote)
    assert sha(HERE/'evaluate.py')==freeze['files']['evaluate.py']
    process=subprocess.run([sys.executable,'-X','utf8','-I','-B',str(HERE/'evaluate.py')],
                           cwd=ROOT,env=os.environ.copy(),timeout=3600)
    assert process.returncode==0,'Post-run audit/evaluation failed; no promotion'
    result=read(HERE/'RESULTS.json')
    state('BRIDGE96_COMPLETE_AUDITED',False,scientific_status=result['status'],decision=result['decision'],
          next_action='R62_REVIEW_DIAGNOSIS_AND_SELECT_MATCHED_R63_LEARNING_PILOT')
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf-8') as f:
        f.write('\n'+utc()+' R61-C complete audited: '+result['decision']+'; raw metrics '+json.dumps(result['raw'])+
                '. Observed development, exposed weights; no new model/training/submission. See r61_full_base_bridge96/RESULTS.json. Reminders PAUSED.\n')
if __name__=='__main__':
    try:main()
    except Exception:
        save(HERE/'monitor_failure.json',dict(utc=utc(),error=traceback.format_exc(),gpu_relaunched=False))
        if '--check' not in sys.argv:
            state('BRIDGE96_COORDINATOR_FAILED_INSPECT_RECEIPTS',False)
        raise
