"""One-shot bounded queue for R5; never retrains or sends competition submissions."""
import hashlib,json,os,re,subprocess,time
from datetime import datetime,timedelta,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CLI=ROOT/'.venv/Scripts/kaggle.exe'
STATE=HERE/'launch_state.json'
LOCK=HERE/'launch_queue.lock'
TARGET='jarturo/casmi26-r5-joint-views-gpu'
BLOCKERS=('jarturo/casmi26-r3-molecular-graph-residual-gpu','jarturo/casmi26-r4-isomer-motifs-gpu')

def now():return datetime.now(timezone.utc)
def read():return json.loads(STATE.read_text(encoding='utf-8-sig'))
def write(s):
    temporary=STATE.with_suffix('.tmp');temporary.write_text(json.dumps(s,indent=2),encoding='utf-8');temporary.replace(STATE)
def log(s):print(now().isoformat()+' '+s,flush=True)
def call(*args):
    p=subprocess.run([str(CLI),*args],cwd=ROOT,capture_output=True,text=True,timeout=90,
                     creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return (p.stdout+'\n'+p.stderr).strip()
def status(slug):
    output=call('kernels','status',slug)
    match=re.search(r'KernelWorkerStatus\.(\w+)',output)
    return match.group(1) if match else 'UNKNOWN',output

def main():
    fd=os.open(LOCK,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as f:json.dump(dict(pid=os.getpid(),started_utc=now().isoformat()),f)
    try:
        s=read()
        assert s['state']=='WAITING_FOR_GPU_SLOT_PUSH_REJECTED',s['state']
        assert hashlib.sha256((HERE/'kernel.py').read_bytes()).hexdigest()==s['kernel_sha256']
        assert json.loads((HERE/'preflight/preflight.json').read_text())['status']=='PASS'
        s.update(queue_pid=os.getpid(),queue_started_utc=now().isoformat(),queue_deadline_utc=(now()+timedelta(hours=2)).isoformat())
        write(s);previous=None;log('One-shot queue started; no changes to running R3/R4.')
        while now()<datetime.fromisoformat(s['queue_deadline_utc']):
            observed={slug:status(slug)[0] for slug in BLOCKERS}
            if observed!=previous:log('Blockers '+json.dumps(observed));previous=observed
            if any(x in ('COMPLETE','ERROR','CANCELLED','CANCELED') for x in observed.values()):
                target_state,target_output=status(TARGET)
                if target_state!='UNKNOWN':
                    s=read();s.update(state='EXISTING_REMOTE_RUN_DO_NOT_DUPLICATE',remote_status=target_state,
                                    reconciled_utc=now().isoformat());write(s);log('Existing R5 detected; did not push.');return
                if not any(x in target_output.lower() for x in ('404','not found','not exist','403','could not find')):
                    s=read();s.update(state='RECONCILIATION_UNCERTAIN_NO_PUSH',status_response=target_output[-1200:]);write(s)
                    log('Cannot establish absence of remote R5; no push.');return
                # One push attempt only, recorded first. Ambiguous outcomes require reconciliation.
                s=read();s.update(state='QUEUED_PUSH_IN_PROGRESS',push_attempt_utc=now().isoformat());write(s)
                receipt=call('kernels','push','-p',str(HERE),'-t','10800','--accelerator','NvidiaTeslaT4')
                (HERE/'queued_push_receipt.txt').write_text(receipt,encoding='utf-8');log(receipt)
                if 'successfully pushed' not in receipt:
                    s.update(state='QUEUED_PUSH_FAILED_NO_AUTORETRY');write(s);return
                version=re.search(r'Kernel version (\d+) successfully pushed',receipt)
                s.update(state='PUSHED',kernel_version=int(version.group(1)) if version else None,
                         push_confirmed_utc=now().isoformat());write(s)
                log('R5 submitted to Kaggle. Queue finished.');return
            time.sleep(45)
        s=read();s.update(state='QUEUE_TIMEOUT_NO_PUSH');write(s);log('Two-hour queue deadline reached; no push.')
    finally:
        LOCK.unlink(missing_ok=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        log(type(exc).__name__+': '+str(exc));raise
