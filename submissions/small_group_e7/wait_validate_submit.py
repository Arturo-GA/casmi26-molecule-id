"""One finite E7 job: wait, verify outputs, submit v1 once, observe score.
No scheduler, no repeat submissions, no notebook relaunches.
"""
import os,csv,io,json,time,subprocess,sys,hashlib
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
CLI=Path(sys.executable).with_name('kaggle.exe')
KERNEL='jarturo/casmi26-small-group-generation-e7-cpu'
COMP='enveda-CASMI26-molecule-id-mass-spectra'
MESSAGE='E7-v1-small-groups-20261004: baseline control 0.230; preserve top5; add up to5 generated small-group candidates; CPU'
LEDGER=HERE/'submission_ledger.json'
LOCK=HERE/'submission_attempted.lock'
STATE=HERE/'watch_state.json'
def now():return datetime.now(timezone.utc).isoformat()
def save(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2),encoding='utf-8');temp.replace(path)
def state(status,**kwargs):
    value=dict(status=status,updated_utc=now(),pid=os.getpid(),**kwargs);save(STATE,value)
    print(json.dumps(value),flush=True)
def command(args,timeout=120):
    result=subprocess.run([str(CLI),*args],capture_output=True,text=True,timeout=timeout)
    if result.returncode:
        (HERE/'watch_last_command_error.txt').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
        raise RuntimeError('Kaggle command failed; see watch_last_command_error.txt')
    return result.stdout
def submissions():
    output=command(['competitions','submissions','-c',COMP,'--csv'])
    return [r for r in csv.DictReader(io.StringIO(output)) if r.get('description')==MESSAGE]
def fetch_outputs():
    command(['kernels','output',KERNEL,'-p',str(HERE/'run_v1'),'--file-pattern',r'(submission.*\.csv|diagnostics\.csv|.*\.log)$','--page-size','200'],timeout=300)
def verify():
    import pandas as pd
    from rdkit import Chem,RDLogger
    RDLogger.DisableLog('rdApp.*')
    sub=pd.read_csv(HERE/'run_v1/submission.csv');control=pd.read_csv(HERE/'run_v1/submission_control.csv')
    assert list(sub.columns)==['molecule_id','smiles'] and list(control.columns)==list(sub.columns)
    assert len(sub)>0 and sub.molecule_id.tolist()==control.molecule_id.tolist()
    assert not sub.molecule_id.duplicated().any() and not sub.isna().any().any()
    for a,b in zip(sub.smiles,control.smiles):
        aa=a.split(';');bb=b.split(';')
        assert 1<=len(aa)<=25 and aa[:5]==bb[:5]
        assert all(s and Chem.MolFromSmiles(s) is not None for s in aa)
    result=dict(status='PASS',rows=len(sub),changed_rows=int((sub.smiles!=control.smiles).sum()),sha256=hashlib.sha256((HERE/'run_v1/submission.csv').read_bytes()).hexdigest())
    save(HERE/'output_validation.json',result);return result
def main():
    state('WAITING_KERNEL')
    deadline=time.monotonic()+100*60;last=None
    while time.monotonic()<deadline:
        try:status=command(['kernels','status',KERNEL]).strip()
        except Exception:
            state('READ_RETRY_KERNEL');time.sleep(60);continue
        if status!=last:state('WAITING_KERNEL',kernel_status=status);last=status
        if 'COMPLETE' in status:break
        if any(s in status for s in ['ERROR','CANCEL','FAILED']):
            fetch_outputs();state('KERNEL_FAILED',kernel_status=status);return
        time.sleep(60)
    else:state('KERNEL_WAIT_TIMEOUT');return
    state('VALIDATING_OUTPUTS');fetch_outputs();validation=verify()
    ledger=json.loads(LEDGER.read_text());ledger.update(status='OUTPUT_VALIDATED',output_validation=validation);save(LEDGER,ledger)
    existing=submissions()
    if not existing:
        # A crash/unknown network outcome must never cause a duplicate submission.
        with LOCK.open('x',encoding='utf-8') as f:f.write(now())
        state('SUBMITTING_ONCE',kernel_version=1)
        ledger.update(status='SUBMISSION_REQUEST_STARTED',submission_message=MESSAGE,request_started_utc=now());save(LEDGER,ledger)
        try:
            output=command(['competitions','submit',COMP,'-k',KERNEL,'-v','1','-f','submission.csv','-m',MESSAGE],timeout=180)
            (HERE/'submission_receipt.txt').write_text(output,encoding='utf-8')
        except Exception:
            state('SUBMISSION_OUTCOME_UNKNOWN_NO_RETRY')
            # Read-only reconciliation below; never repeat the mutating request.
    deadline=time.monotonic()+120*60
    while time.monotonic()<deadline:
        try:matches=submissions()
        except Exception:time.sleep(60);continue
        if matches:
            record=matches[0];save(HERE/'submission_result.json',record)
            ledger=json.loads(LEDGER.read_text());ledger.update(status=record.get('status'),submitted_to_competition=True,submission_ref=record.get('ref'),public_score=record.get('publicScore'),submission_date=record.get('date'));save(LEDGER,ledger)
            observation=(record.get('status'),record.get('publicScore'))
            if observation!=last:state('WAITING_SCORE',submission=record);last=observation
            if 'COMPLETE' in record.get('status',''):
                state('COMPLETE',submission=record);return
            if any(s in record.get('status','') for s in ['ERROR','CANCEL','FAILED']):
                state('SUBMISSION_FAILED',submission=record);return
        time.sleep(60)
    state('SCORE_PENDING_AT_WAIT_LIMIT')
if __name__=='__main__':
    try:main()
    except Exception as e:
        state('STOPPED_ERROR',error=type(e).__name__+': '+str(e));raise
