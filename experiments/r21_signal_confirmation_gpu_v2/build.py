"""Build a private self-contained payload and immutable manifest; no execution."""
import ast,hashlib,json,shutil,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];R10=ROOT/'experiments/r10_r8_confirmation_0479_gpu';P1=ROOT/'experiments/r21_connected_evidence';R22=ROOT/'experiments/r22_selective_reranker_v2';UP=HERE/'upload';STAGE=HERE/'staging';STAGE.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def copy(src,dst):dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
def main():
    assert not (HERE/'push_intent.json').exists(),'Launched payload is frozen; use a new version folder for a new scientific build. Mount-only correction uses repair_mount.py.'
    assert read(HERE/'input_audit.json')['status']=='PASS_V2_INPUT_RELEASE_GATE'
    check=read(R22/'checks/synthetic_final_audit/check.json');assert check['status']=='PASS' and check['train_sha256']==sha(R22/'train.py')
    pins=read(P1/'completion_manifest.json')
    for rel,value in pins['hashes'].items():assert sha(P1/rel)==value,rel
    for name in ('public_0479.ipynb','rdkit_bootstrap.py','r6_frozen.py','r8_head.py','score_r8.py','pack_inference.py','pack_helpers.py','fragment_engine.py','physical_gpu.py','evaluate.py','preflight_gpu.py','metric_key.py'):
        copy(R10/'upload'/name,UP/name)
    for p in (R10/'upload').glob('model_*.pt'):copy(p,UP/p.name)
    adapter=(R10/'public_adapter.py').read_text(encoding='utf-8')
    needle="or item.get('errors') or item.get('n_pred_fail',0)"
    replacement="or any(not str(e).startswith(('smiles rejected (inchi round trip):', 'smiles rejected (element outside VALID_ATOM_NUM):')) for e in item.get('errors',[])) or item.get('n_pred_fail',0)"
    assert adapter.count(needle)==1;adapter=adapter.replace(needle,replacement)
    adapter=adapter.replace("integrity['faults']=faults", "integrity['nonfatal_candidate_rejections']={k:v.get('errors',[]) for k,v in integrity['stages'].items() if v.get('errors')}\n    integrity['faults']=faults")
    ast.parse(adapter);(UP/'public_adapter.py').write_text(adapter,encoding='utf-8')
    for name in ('make_features.py','confirm.py','preflight_pipeline.py','preflight_training_path.py','PROTOCOL.txt','input_audit.json'):copy(HERE/name,UP/name)
    for name in ('common.py','graph_fragments.py','gpu_features.py','prepare.py'):
        source=(P1/name).read_text(encoding='utf-8')
        if name=='common.py':
            assert source.count('HERE=Path(__file__).resolve().parent')==1
            source=source.replace('HERE=Path(__file__).resolve().parent',"HERE=Path(os.environ['R21_WORK']).resolve()")
        dest=STAGE/'engine'/name;dest.parent.mkdir(exist_ok=True);dest.write_text(source,encoding='utf-8');ast.parse(source)
    for name in ('queries.npz','queries.json','molecules.json','fragments.npz'):copy(P1/'inputs'/name,STAGE/'fixture/inputs'/name)
    copy(P1/'checks/cpu_reference.npz',STAGE/'fixture/checks/cpu_reference.npz')
    for p in (ROOT/'experiments/r14_public_base_families/upload').iterdir():
        if p.is_file():copy(p,STAGE/'family'/p.name)
    for p in (R22/'upload').iterdir():
        if p.is_file():copy(p,STAGE/'r22'/p.name)
    for name in ('model.py','train.py','frozen_base.py','PROTOCOL.txt'):copy(R22/name,STAGE/'r22_code'/name)
    archive=UP/'runtime_assets.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(STAGE.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(STAGE).as_posix())
    for p in [*UP.glob('*.py'),*STAGE.rglob('*.py'),HERE/'kernel.py']:ast.parse(p.read_text(encoding='utf-8'))
    old=read(R10/'upload/launch_manifest.json');panel=read(UP/'panel_manifest.json')
    manifest=dict(experiment='R21-CONFIRM-THEN-R22',files={p.name:sha(p) for p in UP.iterdir() if p.is_file() and p.name not in ('launch_manifest.json','dataset-metadata.json')},weights=old['weights'],panel_counts=panel['counts'],kernel_sha256=sha(HERE/'kernel.py'),public_source_sha256=sha(UP/'public_0479.ipynb'),parent_R21_manifest_sha256=sha(P1/'completion_manifest.json'),automatic_R22_after_audited_decision=True,statistical_decision_can_be_inconclusive=True,competition_submission=False,private=True,source_derivation=dict(parent_adapter=sha(R10/'public_adapter.py'),candidate_rejection_diagnostics_only_changed=True,feature_math_unchanged=True),r22_protocol_sha256=sha(R22/'PROTOCOL.txt'))
    (UP/'launch_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');(UP/'dataset-metadata.json').write_text(json.dumps(dict(id='jarturo/casmi26-r21-r22-private-inputs',title='CASMI26 R21 Confirmation and R22 Private Inputs',licenses=[dict(name='other')]),indent=2),encoding='utf-8')
    meta=read(R10/'kernel-metadata.json');meta.update(id='jarturo/casmi26-r21-confirm-then-r22-reranker-gpu',title='CASMI26 R21 Confirm then R22 Reranker GPU');meta['dataset_sources']=[s for s in meta['dataset_sources'] if s!='jarturo/casmi26-r10-confirmation-private-inputs']+['jarturo/casmi26-r21-r22-private-inputs'];(HERE/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    report=dict(status='BUILT_NOT_LAUNCHED',input_files=len(manifest['files']),payload_bytes=sum(p.stat().st_size for p in UP.iterdir() if p.is_file()),kernel_sha256=manifest['kernel_sha256'],input_manifest_sha256=sha(UP/'launch_manifest.json'),panel_counts=panel['counts'],r22_training_counts=read(R22/'upload/data_manifest.json')['pretrain_counts'])
    (HERE/'build_manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
