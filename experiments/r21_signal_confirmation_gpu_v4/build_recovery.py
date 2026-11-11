"""Prepare a private recovery payload; never launch or read query answers."""
import ast
import base64
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'r21_signal_confirmation_gpu_v2'
UP = HERE/'upload'
CACHE = UP/'recovery_cache'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def copy(src,dst): dst.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(src,dst)

assert not (HERE/'push_intent.json').exists(), 'Recovery launch already frozen'
assert read(OLD/'diagnosis/engine2_coverage_audit.json')['status']=='PASS_EXPLAINED_ZERO_CANDIDATES'
assert read(OLD/'failure_v2_output/pipeline_identity.json')['input_manifest_sha256']==sha(OLD/'upload/launch_manifest.json')
copy(HERE/'recovery.py',UP/'recovery.py')
copy(HERE/'PROTOCOL_AMENDMENT.txt',UP/'PROTOCOL_AMENDMENT.txt')
for name in ['eng_lists.json','pc_lists.json','baseline_submission.csv','pipeline_identity.json','pipeline_failure.json',
             'submission_pipeline.log','ice_work/ice_in.json','ice_work/ice_out.json','ice_work/ice_out.json.meta.json',
             'gl_work/gl_in.json','gl_work/gl_out.json','gl_work/gl_out.json.meta.json',
             'n1_work/n1_in.json','n1_work/n1_out.json','n1_work/n1_out.json.meta.json']:
    copy(OLD/'failure_v2_output'/name,CACHE/name)
V3=HERE.parent/'r21_signal_confirmation_gpu_v3'
copy(V3/'output/recovery_base_engine1.json',CACHE/'recovery_base_engine1.json')
copy(V3/'output/recovery_replay_audit.json',CACHE/'recovery_replay_audit_v3.json')
copy(V3/'output/submission.csv',CACHE/'postflight_submission_v3.csv')
copy(OLD/'diagnosis/engine2_coverage_audit.json',CACHE/'engine2_coverage_audit.json')
copy(OLD/'diagnosis/engine2/pv.py',CACHE/'pv.py')
for p in (OLD/'diagnosis/mass_catalogues').glob('*.npy'):
    copy(p,CACHE/'mass_catalogues'/p.name)

nb=read(OLD/'upload/public_0479.ipynb')
tree=ast.parse(''.join(nb['cells'][10]['source']))
value=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FROZEN_B64' for t in n.targets))
inner=json.loads(base64.b64decode(ast.literal_eval(value)))
cells={str(i):hashlib.sha256(''.join(inner['cells'][i]['source']).encode()).hexdigest() for i in (32,34,39,41,48,50)}
(CACHE/'cell_hashes.json').write_text(json.dumps(cells,indent=2))

adapter=(OLD/'upload/public_adapter.py').read_text(encoding='utf-8')
old="        exec(compile(code,f'pipeline_cell_{i}','exec'),scope)"
assert adapter.count(old)==1
adapter=adapter.replace(old,"        from recovery import patch_cell\n        code=patch_cell(i,code,scope)\n"+old)
old="str(e).startswith(('smiles rejected (inchi round trip):', 'smiles rejected (element outside VALID_ATOM_NUM):'))"
assert adapter.count(old)==1
adapter=adapter.replace(old,'benign_rejection(e)')
adapter=adapter.replace('from pathlib import Path','from pathlib import Path\nfrom recovery import benign_rejection',1)
old="    integrity['faults']=faults;integrity['status']='PASS' if not faults else 'DEGRADED'"
assert adapter.count(old)==1
new="""    replay=json.loads((root/'recovery_replay_audit.json').read_text())
    coverage=json.loads((root/'engine2_coverage_status.json').read_text())
    if replay.get('status')!='PASS_EXACT_REPLAY' or replay.get('queries')!=480 or replay.get('changed_rankings')!=0:faults.append('recovery_replay_failed')
    postflight=json.loads((root/'recovery_postflight_replay.json').read_text())
    if postflight.get('status')!='PASS_EXACT_REPLAY' or postflight.get('queries')!=480 or postflight.get('changed_rankings')!=0:faults.append('recovery_postflight_replay_failed')
    integrity['recovery_postflight_replay']=postflight
    integrity['recovery_replay']=replay
    integrity['engine2_coverage']=coverage
    integrity['protocol_amendment']='R21 recovery v4: documented zero-candidate abstention, all 480 retained'
"""+old
adapter=adapter.replace(old,new)
adapter=adapter.replace("'export label-free candidate context']", "'export label-free candidate context','R21 exact channel-cache reuse','R21 documented zero-candidate abstention']")
adapter=adapter.replace('runner query override, strict benchmark path assertion, diagnostic export',
                        'runner query override, strict benchmark path assertion, diagnostic export, R21 exact channel-cache reuse and documented zero-candidate abstention')
adapter=adapter.replace('"""Query-path-only adaptation of the pinned public MIDX pipeline; no answer access."""',
                        '"""Pinned MIDX continuation: exact channel caches and explicit zero-candidate abstention; no answer access."""')
ast.parse(adapter);(UP/'public_adapter.py').write_text(adapter,encoding='utf-8')
manifest=dict(experiment='R21_RECOVERY_V4',original_input_manifest_sha256=sha(OLD/'upload/launch_manifest.json'),
              original_notebook_sha256=sha(OLD/'upload/public_0479.ipynb'),original_kernel_version=3,
              query_sha256=sha(OLD/'upload/queries.parquet'),query_answers_read=False,all_480_retained=True,
              requires_exact_replay=True,files={p.relative_to(UP).as_posix():sha(p) for p in sorted(UP.rglob('*'))
              if p.is_file() and p.name not in ('recovery_manifest.json','dataset-metadata.json') and '__pycache__' not in p.parts})
(UP/'recovery_manifest.json').write_text(json.dumps(manifest,indent=2))
(UP/'dataset-metadata.json').write_text(json.dumps(dict(id='jarturo/casmi26-r21-recovery-v4-private',title='CASMI26 R21 Recovery v4 Private',licenses=[dict(name='other')]),indent=2))

kernel=(OLD/'kernel.py').read_text(encoding='utf-8')
assert 'DEADLINE=START+35000' in kernel
kernel=kernel.replace('DEADLINE=START+35000','DEADLINE=START+21000')
old="    os.environ['PYTHONPATH']=str(payload)+os.pathsep+os.environ.get('PYTHONPATH','')"
assert kernel.count(old)==1
insert="""    repair_marker=next(p for p in Path('/kaggle/input').rglob('recovery_manifest.json') if hashlib.sha256(p.read_bytes()).hexdigest()=='REPAIR_SHA')
    repair=read(repair_marker)
    assert repair['original_input_manifest_sha256']==PINNED_INPUT_MANIFEST_SHA
    for rel,digest in repair['files'].items():
        assert not Path(rel).is_absolute() and '..' not in Path(rel).parts
        src=repair_marker.parent/rel;assert hashlib.sha256(src.read_bytes()).hexdigest()==digest,rel
        dst=payload/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    os.environ['R21_RECOVERY_ROOT']=str(payload/'recovery_cache')
    save(ROOT/'recovery_mount_audit.json',dict(status='PASS',manifest_sha256=hashlib.sha256(repair_marker.read_bytes()).hexdigest(),files_checked=len(repair['files']),prior_failed_version=2))
    print('RECOVERY PAYLOAD VERIFIED',len(repair['files']),'files',flush=True)
""".replace('REPAIR_SHA',sha(UP/'recovery_manifest.json'))
kernel=kernel.replace(old,insert+old)
old="    stage('01_signal_and_training_preflight',[payload/'preflight_pipeline.py',payload,ROOT/'checks'],300)"
assert kernel.count(old)==1
kernel=kernel.replace(old,"    stage('00a_recovery_preflight',[payload/'recovery.py',payload],300)\n"+old)
kernel=kernel.replace("stage('02_public_baseline',[payload/'public_adapter.py',payload],27000)","stage('02_public_baseline',[payload/'public_adapter.py',payload],14400)")
ast.parse(kernel);(HERE/'kernel.py').write_text(kernel,encoding='utf-8')
meta=read(OLD/'kernel-metadata.json');meta.pop('id_no',None)
meta['dataset_sources']=[*meta['dataset_sources'],'jarturo/casmi26-r21-recovery-v4-private']
(HERE/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
launch=HERE/'launch';launch.mkdir(exist_ok=True)
copy(HERE/'kernel.py',launch/'kernel.py');copy(HERE/'kernel-metadata.json',launch/'kernel-metadata.json')
report=dict(status='BUILT_NOT_LAUNCHED',recovery_manifest_sha256=sha(UP/'recovery_manifest.json'),kernel_sha256=sha(HERE/'kernel.py'),
            input_files=len(manifest['files']),payload_bytes=sum(p.stat().st_size for p in UP.rglob('*') if p.is_file()),
            estimated_R21_minutes=[30,90],estimated_R22_minutes=[30,90],hard_seconds=21000,
            prior_failed_scientific_seconds=13143.422506029,submission=False)
(HERE/'build_manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
