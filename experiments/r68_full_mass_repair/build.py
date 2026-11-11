"""Build two private, isolated full0480 arms from exact audited source."""
import ast,hashlib,json,shutil,argparse,sys
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
PREV=ROOT/'experiments/r61_full_base_bridge96'
PILOT=ROOT/'experiments/r67b_generation_repairs'
DATASET='jarturo/casmi26-r68-full-mass-repair-inputs'
ARMS={'baseline_observer':'jarturo/casmi26-r68-full-control','mass_delta_only':'jarturo/casmi26-r68-full-mass-repair'}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def once(text,old,new):
    assert text.count(old)==1,old[:100]
    return text.replace(old,new)

def adapter_source():
    src=(PREV/'upload/public_adapter.py').read_text(encoding='utf-8')
    tree=ast.parse(src);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='patched_runner')
    lines=src.splitlines(keepends=True)
    lines[node.lineno-1:node.end_lineno]=['from runner_patch import patched_runner\n']
    src=''.join(lines)
    src=once(src,"    for name,h in pins['files'].items():assert sha(payload/name)==h,name",
      "    for name,h in pins['files'].items():assert sha(payload/name)==h,name\n    from source_preflight import check\n    check(payload,root/'r68_source_preflight.json')\n    from bootstrap import verify_weights\n    verified_engine1=verify_weights(payload)")
    src=once(src,"    train=next(p for p in Path('/kaggle/input').rglob('train.parquet') if 'enveda' in str(p))",
      "    trains=[p for p in Path('/kaggle/input').rglob('train.parquet') if 'enveda-CASMI26-molecule-id-mass-spectra' in str(p)]\n    assert len(trains)==1\n    train=trains[0]")
    src=once(src,"os.environ.update(R61_COMP=str(comp),R61_PAYLOAD=str(payload),R61_AUDIT_DIR=str(root),",
      "os.environ.update(R61_COMP=str(comp),R61_PAYLOAD=str(payload),R61_AUDIT_DIR=str(root),R68_PAYLOAD=str(payload),R68_MASK_AUDIT_DIR=str(root),")
    anchor="    reference={name:json.loads((root/('r61_reference_'+name+'.json')).read_text()) for name in ('main','engine2')}"
    start=src.index(anchor);end=src.index("if __name__=='__main__':main()",start)
    tail="""    f=pd.read_parquet(root/'neural_candidate_features.parquet')
    assert f.neural_ok.all() and np.isfinite(f.neural_score).all()
    report=dict(status='PASS_TECHNICAL_ONLY' if not faults else 'FAILED_RUNTIME_INTEGRITY',faults=faults,
        source_sha256=SOURCE_SHA,source_adaptations=adaptations,queries=len(final),candidate_counts=counts,
        simulator_coverage=rejects,physical=physical,merge=merge,
        public_model_pins_verified=True,two_scorers_applied=True,second_scorer_sha256=SECOND_SHA,
        verified_engine1_weights=verified_engine1,outcome_metrics_computed=False,public_final_weights_exposed=True,
        sealed_reserves_opened=False,submission_requested=False,final_sha256=sha(root/'submission.csv'))
    (root/'r68_legacy_integrity.json').write_text(json.dumps(report,indent=2,default=str))
    assert not faults,faults
    from full_audit import finish
    finish(root,payload,pins,report)
    print('R68 FULL BASE COMPLETE',os.environ['R68_ARM'],flush=True)
"""
    src=src[:start]+tail+src[end:]
    src=src.replace('r61_baseline_0480_masked.csv','r68_final_0480.csv')
    compile(src,'r68_public_adapter.py','exec');return src

def main(revision=None):
    destination=HERE if revision is None else HERE/'revisions'/revision
    assert revision is None or (revision.startswith('v') and revision[1:].isdigit())
    if revision is not None and int(revision[1:]) >= 3:
        gate=read(HERE/'GPU_RELEASE_GATE.json')
        assert gate['status']=='CONTROL_READY_AFTER_INPUT_AUDIT', 'R68 GPU release blocked: real-input/integration audit pending'
        assert gate['real_query_windows_validated']==gate['required_real_query_windows']==20
        assert gate['public_probe_regression_passed'] and gate['engine2_reuse_integrated'] and gate['control_ready']
    assert not (destination/'BUILD.json').exists() and not (destination/'upload').exists()
    assert shutil.disk_usage(ROOT).free>=20*2**30
    old=read(PREV/'upload/launch_manifest.json');pilot=read(PILOT/'BUILD.json')
    result=read(PILOT/'evaluation_v1/RESULTS.json')
    assert result['paired_vs_original']['withdrawn']['mass_delta_only']['paired_counts']['generated_target']['new_successes']>=1
    for name,digest in old['files'].items():
        if name in ('public_0480.ipynb','final_model.pt','config_used.json','metric_key.py','sitecustomize.py','public_adapter.py'):
            assert sha(PREV/'upload'/name)==digest,name
    imports=['component_mask.py','generation_patch.py','legacy_mask.py','reference_identity_lookup.parquet',
             'reference_mask.json','queries.parquet','sample.csv','safe_manifest.json']
    pilotpins=read(PILOT/'upload/launch_manifest.json')
    for n in imports:assert sha(PILOT/'upload'/n)==pilotpins['files'][n],n
    own=['integration.py','runner_patch.py','full_audit.py','bootstrap.py','source_preflight.py','engine2_mask.py','engine2_resume.py','pubchem_mask.py','PROTOCOL.txt','TECHNICAL_RECOVERY_V3.txt']
    files={n:HERE/n for n in own}
    files.update({n:PILOT/'upload'/n for n in imports})
    files.update({n:PREV/'upload'/n for n in ['public_0480.ipynb','final_model.pt','config_used.json','metric_key.py','sitecustomize.py']})
    files['engine1_weight_pins.json']=PILOT/'output/r67b_executed_sources.json'
    from engine2_resume import CACHE_FILES, FREEZE_SHA256
    assert sha(HERE/'ENGINE2_CACHE_FREEZE.json')==FREEZE_SHA256
    files['engine2_cache_freeze.json']=HERE/'ENGINE2_CACHE_FREEZE.json'
    for old_name,flat_name in CACHE_FILES.items():
        files[flat_name]=HERE/'output_v2/baseline_observer'/old_name
    for n,p in files.items():
        assert p.is_file(),n
        if p.suffix=='.py':compile(p.read_text(encoding='utf-8'),n,'exec')
    adapter=adapter_source()
    up=destination/'upload';up.mkdir(parents=True)
    for n,p in files.items():shutil.copyfile(p,up/n)
    (up/'public_adapter.py').write_text(adapter,encoding='utf-8')
    manifest=dict(utc=datetime.now(timezone.utc).isoformat(),experiment='R68_FULL_MASS_REPAIR',n_queries=20,n_spectra=75,
      query_columns=pilotpins.get('query_columns',read(PILOT/'panel/safe_manifest.json')['query_columns']),
      files={p.name:sha(p) for p in sorted(up.iterdir())},source_sha256=old['files']['public_0480.ipynb'],
      second_model_sha256=old['second_model_sha256'],prior_full_sha256=old['prior_full_sha256'],
      arms=list(ARMS),mask_sha256=sha(up/'reference_mask.json'),labels_for_scoring_uploaded=False,
      source_weights_unchanged=True,private=True,submission=False,hard_timeout_seconds=7200)
    (up/'launch_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    dm=read(PREV/'upload/dataset-metadata.json');dm.update(id=DATASET,title='CASMI26 R68 Full Mass Repair Inputs')
    (up/'dataset-metadata.json').write_text(json.dumps(dm,indent=2)+'\n')
    from source_preflight import check
    check(up,destination/'source_preflight_build.json')
    launches={}
    for arm,ref in ARMS.items():
        directory=destination/'launch'/arm;directory.mkdir(parents=True)
        script=(HERE/'kernel_template.py').read_text().replace('__MANIFEST_SHA256__',sha(up/'launch_manifest.json')).replace('__ARM__',arm)
        compile(script,'kernel.py','exec');(directory/'kernel.py').write_text(script,encoding='utf-8')
        meta=read(PREV/'launch/kernel-metadata.json');meta.update(id=ref,title='CASMI26 R68 Full '+('Control' if arm=='baseline_observer' else 'Mass Repair'))
        meta['dataset_sources']=[DATASET if d=='jarturo/casmi26-r61-bridge96-inputs' else d for d in meta['dataset_sources']]
        (directory/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
        launches[arm]=dict(ref=ref,kernel_sha256=sha(directory/'kernel.py'),metadata_sha256=sha(directory/'kernel-metadata.json'))
    report=dict(utc=datetime.now(timezone.utc).isoformat(),status='FROZEN_NOT_LAUNCHED',dataset=DATASET,
      launches=launches,manifest_sha256=sha(up/'launch_manifest.json'),builder_sha256=sha(Path(__file__)),
      payload_bytes=sum(p.stat().st_size for p in up.iterdir()),answers_read=False,labels_uploaded=False,
      reused_development_panel=True,independent_confirmation=False,submission=False,training=False)
    report['revision']=revision or 'v1'
    (destination/'BUILD.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--revision')
    main(parser.parse_args().revision)
