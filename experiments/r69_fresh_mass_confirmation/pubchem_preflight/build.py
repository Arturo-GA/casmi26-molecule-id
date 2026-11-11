"""Freeze the CPU preflight only. No API calls, dataset uploads or launches."""
import argparse
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path

HERE=Path(__file__).resolve().parent
R69=HERE.parent
ROOT=R69.parents[1]
POLICY_SHA='40bb88d743a28bc220ddb6a0e7e70a300c69fd16b9affb8afa26c5d675d4610a'
PAYLOAD_SHA='05d8b54d7a0309401ec08b73400dbc47c9c43d2bdc934f54ce72ecc02245b72d'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main(args):
    target=HERE/'revisions'/('v'+str(args.revision))
    assert not target.exists(),'Never overwrite a frozen CPU preflight revision'
    assert sha(R69/'upload/launch_manifest.json')==PAYLOAD_SHA
    policy=ROOT/'experiments/r68_full_mass_repair/pubchem_mask.py'
    assert sha(policy)==POLICY_SHA
    source_paths={
      'diagnostic.py':HERE/'diagnostic.py','pubchem_mask.py':policy,
      'rdkit_bootstrap.py':ROOT/'research/r67_class3_generation_audit/source0480/frozen/cell_02.py',
      'parser_defer_parity_receipt.json':ROOT/'experiments/r68_full_mass_repair/checks/PUBCHEM_PARSER_DEFER_TESTS.json'}
    parity=json.loads(source_paths['parser_defer_parity_receipt.json'].read_text())
    assert parity['pubchem_mask_sha256']==POLICY_SHA and parity['cases']==44
    assert parity['status']=='PASS_EXACT_PUBLIC_PROBE_PARITY'
    resume_sha=None
    if args.resume_report:
        prior=Path(args.resume_report).resolve();resume_sha=sha(prior)
        assert args.resume_sha256==resume_sha,'Explicit checkpoint content hash required'
        old=json.loads(prior.read_text())
        assert old['protocol']=='R69_REAL_CATALOGUE_PREFLIGHT_V1'
        assert old['status']=='INCOMPLETE_CPU_DIAGNOSIS' and old['completed_windows']<40
        assert old['error'] is None and old['controlled_budget_stop'] and old['stop_reason']=='budget_exhausted'
        assert old['diagnostic_script_sha256']==sha(HERE/'diagnostic.py')
        assert old['bindings']['payload_manifest_sha256']==PAYLOAD_SHA
        source_paths['prior_checkpoint.json']=prior
    else:assert not args.resume_sha256
    sources={n:p.read_bytes().decode('utf-8') for n,p in source_paths.items()}
    hashes={n:sha(p) for n,p in source_paths.items()}
    for n,s in sources.items():
        if n.endswith('.py'):compile(s,n,'exec')
    template=(HERE/'kernel_template.py').read_text()
    kernel='SOURCES = '+repr(sources)+'\nSOURCE_SHA256 = '+repr(hashes)+'\nRESUME_REPORT_SHA256 = '+repr(resume_sha)+'\n'+template
    compile(kernel,'kernel.py','exec')
    launch=target/'launch';launch.mkdir(parents=True)
    (launch/'kernel.py').write_bytes(kernel.encode('utf-8'))
    meta=json.loads((R69/'launch/kernel-metadata.json').read_text())
    meta.update(id='jarturo/casmi26-r69-pubchem-preflight',title='CASMI26 R69 PubChem Preflight',
      enable_gpu=False,enable_tpu=False,enable_internet=False,is_private=True,
      competition_sources=[],kernel_sources=[],model_sources=[])
    meta['dataset_sources']=[
      'jarturo/casmi26-r69-fresh-mass-inputs',
      'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets',
      'dmitriigluzdov/casmi26-pubchem-popularity-prior','metric/rdkit-2026-3-3-wheel']
    (launch/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),status='FROZEN_NOT_LAUNCHED',revision=args.revision,
      ref=meta['id'],dataset_manifest_sha256=PAYLOAD_SHA,kernel_sha256=sha(launch/'kernel.py'),
      metadata_sha256=sha(launch/'kernel-metadata.json'),source_sha256=hashes,
      builder_sha256=sha(__file__),template_sha256=sha(HERE/'kernel_template.py'),
      resume_report_sha256=resume_sha,eta_minutes=[60,100],soft_budget_seconds=6900,hard_timeout_seconds=7200,
      cpu_threads=1,gpu=False,internet=False,models_loaded=False,labels_uploaded=False,
      new_dataset_required=False,research_only=True,submission=False,
      eligibility_not_established_reason='Exact public intermediate generation provenance remains incomplete',
      report_filename='r69_pubchem_preflight.json',completion_filename='r69_cpu_complete.json')
    (target/'BUILD.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--revision',type=int,default=1)
    parser.add_argument('--resume-report');parser.add_argument('--resume-sha256')
    main(parser.parse_args())
