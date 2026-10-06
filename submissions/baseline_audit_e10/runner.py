"""Finite E10/E11 sequence authorized until 2026-10-06 01:00 UTC. No retries of writes."""
import csv,io,json,os,pathlib,re,subprocess,sys,time
from datetime import datetime,timezone
HERE=pathlib.Path(__file__).resolve().parent
CLI=pathlib.Path(sys.executable).with_name('kaggle.exe')
COMP='enveda-CASMI26-molecule-id-mass-spectra'
DEADLINE=datetime.fromisoformat('2026-10-06T01:00:00+00:00')
ORIGINAL={'56842042','56840630','56316979','56303653'}
def now():return datetime.now(timezone.utc)
def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)
def state(s,**kw):
    v=dict(status=s,utc=now().isoformat(),pid=os.getpid(),**kw)
    save(HERE/'watch_state.json',v);print(json.dumps(v),flush=True)
def cmd(args,cwd=None):
    r=subprocess.run([str(CLI),*args],cwd=cwd,capture_output=True,text=True,timeout=300)
    if r.returncode or re.search(r'\b[45]\d\d Client Error',r.stdout+r.stderr):
        (HERE/'last_error.txt').write_text(r.stdout+'\n'+r.stderr)
        raise RuntimeError('Kaggle request failed; see last_error.txt; do not blindly retry')
    return r.stdout
def submissions():return list(csv.DictReader(io.StringIO(cmd(['competitions','submissions','-c',COMP,'--csv']))))
def permitted():
    assert now()<DEADLINE,'DEADLINE_REACHED'
    records=submissions();new=[r for r in records if r['ref'] not in ORIGINAL]
    assert len(new)<3,'THREE_ADDITIONAL_SUBMISSIONS_REACHED'
    quota=cmd(['competitions','submission-limits',COMP])
    assert int(re.search(r'Remaining today:\s*(\d+)',quota).group(1))>0,'DAILY_QUOTA_EXHAUSTED'
    return records
def wait(kernel):
    last=None
    while now()<DEADLINE:
        s=cmd(['kernels','status',kernel]).strip()
        if s!=last:state('WAITING_KERNEL',kernel=kernel,detail=s);last=s
        if 'COMPLETE' in s:return
        if any(v in s for v in ['ERROR','FAILED','CANCEL']):raise RuntimeError(s)
        time.sleep(60)
    raise RuntimeError('DEADLINE_REACHED')
def validate(folder,kind):
    from rdkit import Chem,RDLogger
    RDLogger.DisableLog('rdApp.*')
    d=folder/'output';load=json.loads((d/'load_validation.json').read_text())
    assert load['status']=='PASS' and load['engine2']==load['queries'] and load['pubchem']==load['queries']
    for name in ['iceberg','glacier']:
        m=load['simulators'][name];assert m['status']=='ok' and m['n_scored']>0 and not m['errors'] and m.get('n_pred_fail',0)==0
    val=json.loads((d/'experiment_validation.json').read_text());assert val['experiment']==kind and val['status']=='PASS'
    with (d/'submission.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==400 and len({r['molecule_id'] for r in rows})==400
    for r in rows:
        ss=r['smiles'].split(';');assert 1<=len(ss)<=25 and all(Chem.MolFromSmiles(s) is not None for s in ss)
    baseline=HERE.parent/'v29_e9/run_v1/submission_v29_control.csv' if kind=='control' else HERE/'control/output/submission.csv'
    with baseline.open() as f:base=list(csv.DictReader(f))
    assert [r['molecule_id'] for r in rows]==[r['molecule_id'] for r in base]
    changed=sum(a['smiles']!=b['smiles'] for a,b in zip(rows,base))
    if kind=='control':assert changed==0,('VISIBLE_CONTROL_DRIFT',changed)
    save(folder/'validation.json',dict(status='PASS',rows=len(rows),visible_changed_rows=changed,components=load))
def main():
    for kind,slug,label in [('control','casmi26-v29-control-e10','E10-control-v2: exact V29 before E9 rerank; compatible simulator runtime'),('fp_a','casmi26-v29-fp-a-e11','E11-v1: E10 with main FPNet original A instead of full1; no other ranking changes')]:
        folder=HERE/kind;kernel='jarturo/'+slug
        if kind=='fp_a':
            permitted()
            with (folder/'push_attempted.lock').open('x') as f:f.write(now().isoformat())
            state('PUSHING_E11')
            receipt=cmd(['kernels','push','-p','.','-t','28800','--accelerator','NvidiaTeslaT4'],cwd=folder)
            (folder/'push_receipt.txt').write_text(receipt)
            assert 'version 1 successfully pushed' in receipt,receipt
        wait(kernel)
        cmd(['kernels','output',kernel,'-p',str(folder/'output'),'--file-pattern',r'.*(submission\.csv|load_validation\.json|experiment_validation\.json|\.log)$','--page-size','200'])
        validate(folder,kind);state('VALIDATION_PASS',experiment=kind)
        records=permitted();matches=[r for r in records if r['description']==label]
        if not matches:
            with (folder/'submission_attempted.lock').open('x') as f:f.write(label)
            state('SUBMITTING_ONCE',experiment=kind)
            receipt=cmd(['competitions','submit',COMP,'-k',kernel,'-v','1','-f','submission.csv','-m',label])
            (folder/'submission_receipt.txt').write_text(receipt)
            records=submissions();matches=[r for r in records if r['description']==label]
            assert matches,'Unknown outcome: reconcile read-only before retry'
        save(folder/'submission.json',matches[0]);state('SUBMITTED',experiment=kind,submission=matches[0])
        session=HERE.parent/'autonomy_20261005.json';obj=json.loads(session.read_text())
        obj['accepted_additional_submissions']=[r for r in records if r['ref'] not in ORIGINAL];save(session,obj)
    state('E10_E11_SUBMITTED_AWAIT_SCORES')
if __name__=='__main__':
    try:main()
    except Exception as e:state('STOPPED_ERROR',error=repr(e));raise
