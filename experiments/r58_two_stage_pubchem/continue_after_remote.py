"""One-shot status/download/local continuation; never pushes or submits anything."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import sys,time,re,subprocess,traceback,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from r58_local import ROOT,OUT,read,save,sha,utc,disk,verify_remote,state

REF='jarturo/casmi26-r58-two-stage-pubchem-gpu'
CLI=ROOT/'.venv/Scripts/kaggle.exe'
FILES=r'^(COARSE_COMPLETE\.json|PREFLIGHT\.json|numerical_fixture\.npz|proposals\.npz|proposal_structures\.jsonl\.gz|coarse_scores\.npz|RESOURCE_STOP\.json|decode_progress\.json|score_progress\.json)$'

def call(*args):
    result=subprocess.run([str(CLI),*args],cwd=ROOT,text=True,encoding='utf8',errors='replace',capture_output=True,timeout=900)
    # Bounded diagnostic output; never print environment/credentials.
    output=result.stdout+'\n'+result.stderr
    print(output[-6000:],flush=True)
    return result.returncode,output

def preflight():
    assert not (HERE/'REMOTE_MONITOR_RECEIPT.json').exists(),'Monitor already launched; reconcile, do not duplicate'
    assert not (HERE/'LOCAL_LAUNCH_RECEIPT.json').exists() and not (HERE/'RESULTS.json').exists()
    pushed=read(HERE/'PUSH_RECEIPT.json')
    assert pushed['actual_id']==REF and pushed['version']==1
    old=read(HERE/'LOCAL_PREFLIGHT.json');audit=read(HERE/'AUDIT_IMPLEMENTATION_PREFLIGHT.json')
    assert old['status']==audit['status']=='PASS'
    for name,digest in old['code_sha256'].items():
        if name!='audit.py':assert sha(HERE/name)==digest,name
    assert sha(HERE/'audit.py')==audit['audit_sha256']
    for name,digest in read(HERE/'PREPARED.json')['files'].items():assert sha(ROOT/name)==digest,name
    assert disk()>=21 # Reserve at least 1GiB for named remote downloads.
    print('CONTINUATION_PREFLIGHT PASS: exact v1, pinned inputs/code, no existing coordinator.',flush=True)

def reconcile(stage,active,**extra):
    state(stage,active_process=active,**extra)
    path=ROOT/'experiments/research_cycle_20261104.json';cycle=read(path)
    cycle.update(active_process=active,updated_utc=utc())
    for item in cycle['experiments']:
        if item['id']=='R58':item['stage']=stage
    cycle['last_monitor']=dict(utc=utc(),experiment='R58',stage=stage,no_new_submissions=True,local_free_disk_gib=disk(),**extra)
    save(path,cycle)

def main():
    preflight()
    if '--preflight' in sys.argv:return
    receipt=dict(utc=utc(),pid=os.getpid(),interpreter=sys.executable,kernel=REF,version=1,
        script_sha256=sha(Path(__file__)),read_only_remote_actions=True,no_push_or_submission=True,poll_seconds=60)
    with (HERE/'REMOTE_MONITOR_RECEIPT.json').open('x',encoding='utf8') as f:json.dump(receipt,f,indent=2)
    started=time.monotonic();last=None
    while time.monotonic()-started<9000:
        rc,output=call('kernels','status',REF)
        assert rc==0,'Status lookup failed; stop monitor without touching remote job'
        found=re.search(r'KernelWorkerStatus\.([A-Z_]+)',output)
        assert found,'Unrecognized Kaggle state; no action'
        remote=found.group(1)
        save(HERE/'REMOTE_LIVE_STATUS.json',dict(utc=utc(),kernel=REF,status=remote,monitor_pid=os.getpid()))
        if remote!=last:
            print('REMOTE_STATUS',utc(),remote,flush=True);last=remote
        if remote in ('COMPLETE','ERROR','CANCELED','CANCELLED'):
            OUT.mkdir(exist_ok=True);disk()
            reconcile('DOWNLOADING_REMOTE_OUTPUT',True,remote=True,remote_status=remote)
            rc,output=call('kernels','output',REF,'-p',str(OUT),'--page-size','100','--file-pattern',FILES)
            save(HERE/'DOWNLOAD_RECEIPT.json',dict(utc=utc(),returncode=rc,kernel=REF,version=1,pattern=FILES,large_cache_downloaded=False,tail=output[-3000:]))
            if remote!='COMPLETE':
                reconcile('REMOTE_FAILED_REVIEW_REQUIRED',False,remote=True,remote_status=remote)
                return
            if (OUT/'RESOURCE_STOP.json').exists():
                reconcile('REMOTE_RESOURCE_STOP_REVIEW_REQUIRED',False,remote=True,remote_status=remote)
                return
            report=verify_remote()
            save(HERE/'REMOTE_OUTPUT_VERIFIED.json',dict(utc=utc(),kernel=REF,version=1,manifest_sha256=sha(OUT/'COARSE_COMPLETE.json'),
                proposal_unique_rows=report['proposal_unique_rows'],query_rows=report['proposal_query_rows'],cli_returncode=rc,hashes_verified=True))
            reconcile('LOCAL_CONTINUATION_STARTING',True,remote=False,remote_status='COMPLETE')
            subprocess.run([sys.executable,'-I','-B',str(HERE/'run_local.py')],cwd=ROOT,check=True)
            save(HERE/'REMOTE_MONITOR_COMPLETE.json',dict(utc=utc(),status='LOCAL_COMPLETED_AND_AUDITED',results_sha256=sha(HERE/'RESULTS.json')))
            return
        assert remote in ('RUNNING','QUEUED'),'Unexpected nonterminal state'
        time.sleep(60)
    reconcile('REMOTE_MONITOR_TIMEOUT_REVIEW_REQUIRED',True,remote=True,remote_status=last)

if __name__=='__main__':
    try:main()
    except Exception:
        error=traceback.format_exc()
        save(HERE/'CONTINUATION_ERROR.json',dict(utc=utc(),error=error,no_remote_retry=True))
        # Preserve the more specific state written by run_local.py if it failed.
        if not (HERE/'LOCAL_LAUNCH_RECEIPT.json').exists():
            reconcile('CONTINUATION_FAILED_REVIEW_REQUIRED',False,error=error)
        else:
            cycle_path=ROOT/'experiments/research_cycle_20261104.json';cycle=read(cycle_path)
            cycle.update(active_process=False,updated_utc=utc(),next_action='RECONCILE_R58_LOCAL_FAILURE_WITHOUT_RESTART')
            save(cycle_path,cycle)
        raise
