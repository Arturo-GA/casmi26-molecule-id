"""Finite authorized job: probe -> modified experiment -> one submission.
Never retries a mutating request; aborts if validation fails. No scheduled runs.
"""
import csv,io,json,os,pathlib,subprocess,sys,time,hashlib
from datetime import datetime,timezone
HERE=pathlib.Path(__file__).resolve().parent
CLI=pathlib.Path(sys.executable).with_name('kaggle.exe')
PROBE='jarturo/casmi26-v29-load-probe';KERNEL='jarturo/casmi26-v29-parsimony-e9'
COMP='enveda-CASMI26-molecule-id-mass-spectra'
MESSAGE='E9-v1 V29 + isomer fragmentation parsimony; no ID lookup; fixed weight0.20; one/two cuts1/0.6'
def save(name,obj):
    path=HERE/name;tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8');tmp.replace(path)
def state(s,**kw):
    obj=dict(status=s,utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**kw)
    save('watch_state.json',obj);print(json.dumps(obj),flush=True)
def cmd(args,cwd=None,timeout=300):
    p=subprocess.run([str(CLI),*args],cwd=cwd,capture_output=True,text=True,timeout=timeout)
    if p.returncode:
        (HERE/'last_command_error.txt').write_text(p.stdout+'\n'+p.stderr)
        raise RuntimeError('Kaggle command failed; see last_command_error.txt')
    return p.stdout
def download(kernel,dest):
    cmd(['kernels','output',kernel,'-p',str(HERE/dest),'--file-pattern',r'.*(submission.*\.csv|load_validation\.json|e9_.*\.json|\.log)$','--page-size','200'])
def wait_kernel(kernel,minutes):
    deadline=time.monotonic()+minutes*60;last=''
    while time.monotonic()<deadline:
        try:s=cmd(['kernels','status',kernel])
        except Exception:time.sleep(60);continue
        if s!=last:state('WAITING_KERNEL',kernel=kernel,detail=s.strip());last=s
        if 'COMPLETE' in s:return
        if any(v in s for v in ['ERROR','FAILED','CANCEL']):
            download(kernel,'failed_outputs');raise RuntimeError(s)
        time.sleep(60)
    raise RuntimeError('Kernel wait timeout')
def verify_load(folder):
    obj=json.loads((folder/'load_validation.json').read_text())
    assert obj['status']=='PASS' and obj['engine2']>0 and obj['pubchem']>0
    for name in ['iceberg','glacier']:assert obj['simulators'][name]['n_scored']>0
    return obj
def verify_submission():
    from rdkit import Chem,RDLogger
    RDLogger.DisableLog('rdApp.*')
    d=HERE/'run_v1';validation=verify_load(d)
    ev=json.loads((d/'e9_validation.json').read_text());assert ev['status']=='PASS'
    def read(path):
        with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
    rows=read(d/'submission.csv');base=read(d/'submission_v29_control.csv')
    assert rows and len(rows)==len(base) and len({r['molecule_id'] for r in rows})==len(rows)
    for a,b in zip(rows,base):
        assert a['molecule_id']==b['molecule_id']
        aa=a['smiles'].split(';');bb=b['smiles'].split(';')
        assert 1<=len(aa)<=25 and sorted(aa)==sorted(bb) and aa[10:]==bb[10:]
        assert all(Chem.MolFromSmiles(s) is not None for s in aa)
    save('output_validation.json',dict(status='PASS',rows=len(rows),load=validation,e9=ev))
def submissions():
    return [r for r in csv.DictReader(io.StringIO(cmd(['competitions','submissions','-c',COMP,'--csv']))) if r.get('description')==MESSAGE]
def main():
    state('WAITING_LOAD_PROBE');wait_kernel(PROBE,40)
    download(PROBE,'probe_output');v=verify_load(HERE/'probe_output');save('probe_verified.json',v)
    state('LOAD_PROBE_PASS')
    kernel_file=HERE/'experiment/kernel.py';digest=hashlib.sha256(kernel_file.read_bytes()).hexdigest()
    with (HERE/'experiment_push_attempted.lock').open('x') as f:f.write(digest)
    state('PUSHING_EXPERIMENT',sha256=digest)
    receipt=cmd(['kernels','push','-p','.','-t','28800','--accelerator','NvidiaTeslaT4'],cwd=HERE/'experiment')
    (HERE/'push_receipt.txt').write_text(receipt)
    assert 'version 1 successfully pushed' in receipt, receipt
    save('submission_ledger.json',dict(kernel=KERNEL,version=1,sha256=digest,status='KERNEL_RUNNING',submitted=False))
    wait_kernel(KERNEL,490);download(KERNEL,'run_v1');verify_submission()
    state('EXPERIMENT_OUTPUT_PASS')
    matches=submissions()
    if not matches:
        with (HERE/'submission_attempted.lock').open('x') as f:f.write(MESSAGE)
        state('SUBMITTING_ONCE')
        try:
            receipt=cmd(['competitions','submit',COMP,'-k',KERNEL,'-v','1','-f','submission.csv','-m',MESSAGE])
            (HERE/'submission_receipt.txt').write_text(receipt)
        except Exception:state('SUBMISSION_OUTCOME_UNKNOWN_RECONCILE_ONLY')
    deadline=time.monotonic()+9*3600;last=None
    while time.monotonic()<deadline:
        try:matches=submissions()
        except Exception:time.sleep(60);continue
        if matches:
            r=matches[0]
            if r!=last:
                state('WAITING_SCORE',submission=r);last=r
                save('submission_ledger.json',dict(kernel=KERNEL,version=1,sha256=digest,submitted=True,submission=r))
            if 'COMPLETE' in r['status'] or any(s in r['status'] for s in ['ERROR','FAILED']):
                save('submission_result.json',r);state('FINISHED',submission=r);return
        time.sleep(60)
    state('SCORE_WAIT_TIMEOUT_NO_RESUBMIT')
if __name__=='__main__':
    try:main()
    except Exception as e:state('STOPPED_ERROR',error=repr(e));raise
