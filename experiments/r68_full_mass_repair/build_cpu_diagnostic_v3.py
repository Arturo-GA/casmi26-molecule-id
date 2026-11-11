"""Package only the final two real-input windows and explicit partial outcomes."""
import ast,hashlib,json
from datetime import datetime,timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE/'cpu_pubchem_preflight/revisions/v2'
OUT=HERE/'cpu_pubchem_preflight/revisions/v3'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def once(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)

def main():
    assert not (OUT/'BUILD.json').exists(), 'Never overwrite a frozen diagnostic'
    old=read(PREVIOUS/'BUILD.json')
    assert sha(PREVIOUS/'launch/kernel.py')==old['kernel_sha256']
    previous=(PREVIOUS/'launch/kernel.py').read_text(encoding='utf-8')
    assignment=ast.parse(previous).body[0]
    assert isinstance(assignment,ast.Assign) and assignment.targets[0].id=='SOURCES'
    old_sources=ast.literal_eval(assignment.value)
    prior=HERE/'cpu_pubchem_preflight/output_v2/r68_pubchem_catalogue_diagnostic_v2.json'
    report=read(prior)
    assert report['status']=='INCOMPLETE_CPU_DIAGNOSIS' and report['completed_windows']==18
    assert {w['query_index'] for w in report['windows']}==set(range(18))
    source=HERE/'pubchem_catalogue_preflight_v3.py'
    sources={'pubchem_catalogue_preflight_v3.py':source.read_text(encoding='utf-8'),
             'rdkit_bootstrap.py':old_sources['rdkit_bootstrap.py'],
             'prior_diagnostic.json':prior.read_text(encoding='utf-8')}
    assert hashlib.sha256(sources['prior_diagnostic.json'].encode()).hexdigest()==sha(prior)
    for name,text in sources.items():
        if name.endswith('.py'):compile(text,name,'exec')
    body=''.join(previous.splitlines(keepends=True)[assignment.end_lineno:])
    body=once(body,"str(ROOT/'pubchem_catalogue_preflight_v2.py')","str(ROOT/'pubchem_catalogue_preflight_v3.py')")
    body=once(body,"    receipt=dict(status='CPU_DIAGNOSTIC_PROCESS_COMPLETE',elapsed_seconds=time.monotonic()-start,",
      "    diagnostic=json.loads((ROOT/'r68_pubchem_catalogue_diagnostic_v3.json').read_text())\n    assert diagnostic['status'] in ('COMPLETE_CPU_DIAGNOSIS','INCOMPLETE_CPU_DIAGNOSIS')\n    is_complete=diagnostic['status']=='COMPLETE_CPU_DIAGNOSIS'\n    assert not is_complete or diagnostic['completed_windows']==20\n    receipt=dict(status='CPU_DIAGNOSTIC_PROCESS_COMPLETE' if is_complete else 'CPU_DIAGNOSTIC_CHECKPOINT_INCOMPLETE',\n        diagnosis_status=diagnostic['status'],completed_windows=diagnostic['completed_windows'],\n        diagnostic_complete=is_complete,elapsed_seconds=time.monotonic()-start,")
    script='SOURCES = '+repr(sources)+'\n'+body
    compile(script,'kernel.py','exec')
    launch=OUT/'launch';launch.mkdir(parents=True)
    (launch/'kernel.py').write_text(script,encoding='utf-8')
    meta=read(PREVIOUS/'launch/kernel-metadata.json')
    assert meta['enable_gpu'] is False and meta['is_private'] is True and not meta['competition_sources']
    (launch/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    built=dict(utc=datetime.now(timezone.utc).isoformat(),status='FROZEN_NOT_LAUNCHED',
      ref=meta['id'],revision=3,gpu=False,internet=False,new_dataset_upload=False,
      kernel_sha256=sha(launch/'kernel.py'),metadata_sha256=sha(launch/'kernel-metadata.json'),
      source_sha256={name:hashlib.sha256(text.encode()).hexdigest() for name,text in sources.items()},
      prior_report_sha256=sha(prior),prior_complete_windows=18,remaining_windows=[18,19],
      labels_loaded=False,scientific_policy_changed=False,submission=False,
      eta_minutes=[5,10],diagnostic_internal_limit_seconds=1050,hard_child_limit_seconds=1200,
      controlled_budget_checkpoint_is_not_completion=True,unrelated_errors_are_fatal=True)
    (OUT/'BUILD.json').write_text(json.dumps(built,indent=2)+'\n');print(json.dumps(built,indent=2))

if __name__=='__main__':main()
