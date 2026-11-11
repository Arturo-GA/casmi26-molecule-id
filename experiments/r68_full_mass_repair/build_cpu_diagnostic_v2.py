"""Freeze a CPU continuation; preserve v1 and reuse its eight audited windows."""
import ast
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE/'cpu_pubchem_preflight'
OUT=PREVIOUS/'revisions/v2'
PRIOR_SHA='f6a1755c9b503634f9787704db3fff175a556adc6dde7a7f7013ed99cab7ea81'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)

def main():
    assert not (OUT/'BUILD.json').exists(), 'Never overwrite a frozen continuation'
    old=read(PREVIOUS/'BUILD.json')
    assert sha(PREVIOUS/'launch/kernel.py')==old['kernel_sha256']
    previous=(PREVIOUS/'launch/kernel.py').read_text(encoding='utf-8')
    tree=ast.parse(previous); assignment=tree.body[0]
    assert isinstance(assignment,ast.Assign) and assignment.targets[0].id=='SOURCES'
    old_sources=ast.literal_eval(assignment.value)
    prior=PREVIOUS/'output_v1/r68_pubchem_catalogue_diagnostic.json'
    assert sha(prior)==PRIOR_SHA
    report=read(prior)
    assert report['status']=='INCOMPLETE_CPU_DIAGNOSIS' and report['completed_windows']==8
    assert report['anomaly_records']==0
    source=HERE/'pubchem_catalogue_preflight_v2.py'
    sources={'pubchem_catalogue_preflight_v2.py':source.read_text(encoding='utf-8'),
             'rdkit_bootstrap.py':old_sources['rdkit_bootstrap.py'],
             'prior_diagnostic.json':prior.read_text(encoding='utf-8')}
    assert hashlib.sha256(sources['prior_diagnostic.json'].encode()).hexdigest()==PRIOR_SHA
    for name,text in sources.items():
        if name.endswith('.py'):compile(text,name,'exec')
    body=''.join(previous.splitlines(keepends=True)[assignment.end_lineno:])
    body=once(body,"str(ROOT/'pubchem_catalogue_preflight.py')","str(ROOT/'pubchem_catalogue_preflight_v2.py')")
    body=once(body,"'--max-seconds','1050'],","'--max-seconds','1050','--resume-report',str(ROOT/'prior_diagnostic.json')],")
    body=once(body,"child_start=time.monotonic()","child_start=time.monotonic();reported_anomalies=set()")
    body=once(body,"read.seek(max(0,size-2000))","read.seek(max(0,size-16384))")
    body=once(body,"                    progress=[line for line in tail if line.startswith('PUBCHEM_WINDOW_DIAG')]",
      "                    for line in tail:\n                        if line.startswith('PUBCHEM_FIRST_UNKEYABLE') and line not in reported_anomalies:\n                            print(line,flush=True);reported_anomalies.add(line)\n                    progress=[line for line in tail if line.startswith('PUBCHEM_WINDOW_DIAG')]")
    script='SOURCES = '+repr(sources)+'\n'+body
    compile(script,'kernel.py','exec')
    launch=OUT/'launch';launch.mkdir(parents=True)
    (launch/'kernel.py').write_text(script,encoding='utf-8')
    meta=read(PREVIOUS/'launch/kernel-metadata.json')
    assert meta['enable_gpu'] is False and meta['is_private'] is True and not meta['competition_sources']
    (launch/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    built=dict(utc=datetime.now(timezone.utc).isoformat(),status='FROZEN_NOT_LAUNCHED',
      ref=meta['id'],revision=2,gpu=False,internet=False,new_dataset_upload=False,
      kernel_sha256=sha(launch/'kernel.py'),metadata_sha256=sha(launch/'kernel-metadata.json'),
      source_sha256={name:hashlib.sha256(text.encode()).hexdigest() for name,text in sources.items()},
      prior_report_sha256=PRIOR_SHA,prior_complete_windows=8,remaining_windows=12,
      proposed_processing_order=[14,8,9,10,11,12,13,15,16,17,18,19],
      order_basis='Technical failure trace; not outcomes or group labels',
      labels_loaded=False,scientific_policy_changed=False,submission=False,
      eta_minutes=[10,20],diagnostic_internal_limit_seconds=1050,hard_child_limit_seconds=1200)
    (OUT/'BUILD.json').write_text(json.dumps(built,indent=2)+'\n');print(json.dumps(built,indent=2))

if __name__=='__main__':main()
