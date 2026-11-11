"""One private run: blind R21 confirmation, audited decision, then R22 training."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
os.environ.update(MPLBACKEND='Agg',PYTHONHASHSEED='0',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',NUMBA_CACHE_DIR='/kaggle/working/numba',CUBLAS_WORKSPACE_CONFIG=':4096:8')
os.environ.pop('CASMI_SYNTHETIC_CHECK',None)
import csv,hashlib,json,shutil,signal,subprocess,sys,time,traceback,zipfile
from pathlib import Path
ROOT=Path('/kaggle/working');START=time.monotonic();DEADLINE=START+21000;times={}
# Dataset transport correction: original scientific payload remains byte-identical.
PINNED_INPUT_MANIFEST_SHA='67f149a72bf9f510457439e997071e680ff247b22ba8a570e1b07e790d793b85'
PINNED_ARCHIVE_SHA='4c3a5b2c68b28accc32964f0fc8813e50e59c6d2e1927f2ecb7acf3ec3d1d549'
ASSET_HASHES={'engine/common.py': '344dc9b90b84ae34e54b9ac286bd49a29829f7554b615ff0b50cffd612eb99f4', 'engine/gpu_features.py': '2233d6505aafac9b4aee82d50a2d76dc25b6bf57559325e170b31039808902e0', 'engine/graph_fragments.py': 'bc489173faac1f54d8917d4f4135eb38250892cdfc76a170f52db62435ec7b07', 'engine/prepare.py': '7c647326b3f8001a252106ee3add6bca61a1c5135ae0a9e9b0d904ee06325652', 'family/dataset-metadata.json': '09a91bd8d686b1f9e1c9cebf44775553848db3f9f47a3bdb75185a0f725355fe', 'family/family_rank.py': '836f19d9557543d19b3b389226b02d5b6dbb959c8676bf4a15c8c68ee8e3044f', 'family/finalize.py': 'e3c818b5895c04a27c09f103a832021587465c477398e205c4e24271e98bb60c', 'family/manifest.json': '4bf216acbd63d1f605184979a197f231a7f545cbdfb284993b802b3a894fb137', 'family/model_families_8601.pt': '21bb16cc2e82ecb91d474f3f33dc0a65d91bc7f6ecc5708d445fce8a95ad812a', 'family/model_families_8602.pt': '6c80144c5cd3ffaa0786a70e5a7f889bbf11f69c1ba544dfd1f3bfa1593b9feb', 'family/model_families_8603.pt': '80a012999f9e7a8b5c8cc51ec249a63e535f2241411779a61783a1172f263b04', 'family/model_structure_8601.pt': '19272ced589d62fb868660d56b7a5900fe12775a3c4f3d52212e74ac82d31770', 'family/model_structure_8602.pt': '33f228ec3da7fa5e8ea39a7ff0403fce85500a361cf1ce8fa74be688033fe79f', 'family/model_structure_8603.pt': '85614eca30516215e1deef2153d6867ff9a3f64ef95eeb48b8efea06108cda26', 'family/pack.py': '45afa5f2a2c64e98547190e36579c614e2930bd214aee9e47fecb70e03798c91', 'family/pack_helpers.py': '3b8071b7bdbb3b343b0763bff790fc446c7431adbf78d8d7dffb51a9899c9fa8', 'family/pack_views.py': '843436ac0e0451d725cdf3feca2183181cf91a04d18c10d02fbb0ec96655c05c', 'family/prior.json': 'aaaba5d189aa0d6741883a7bd224fa258e61742e6f25fb90ad9d34d72b04d6ad', 'family/r6_frozen.py': 'b9c5697999850e569b2c8f625543e8f7781a35c882b1c9df33ad1c6037fc51a9', 'family/score.py': 'cdcc256142e99cc08e4cb33d60d7c9853e3993958a72834862292b4984d77d61', 'family/SOURCES.txt': '1214d3362b4637bca80dab06e4e087abcb1752916196d97966ee97e904b15c71', 'family/vocabulary.json': '46e762d2592a2752c4587d5c7db57aec25a09343952658c1f2b2f6de6447a693', 'fixture/checks/cpu_reference.npz': 'f43be9cf0ef32f0cb86126036831ef543a0768d27ddf63bd628674f8b49a139a', 'fixture/inputs/fragments.npz': '0faea4a983c7c3087e2efa1b441e57d622d866703696a1d48ed6c9e0624bfada', 'fixture/inputs/molecules.json': '58d56ef7801c082029bde4e8e81b8a51d8a96affa53949013390cf9b33f40772', 'fixture/inputs/queries.json': 'f6fa7beef3a55fd15a9e69b34afeaa6cb884abab83ce0d7cb3d9646cb57f61ea', 'fixture/inputs/queries.npz': '612d230f63acf9da10e5bf1e2276c2c3cfe12d8c4d12a2c708b39b04bf9add4c', 'r22/adaptation_candidate_keys.json': '3192807ed4c8c87a77f64f45425310219c3d1ede55d4551717f2d1ddfcc4bbab', 'r22/adaptation_features.npz': 'c4e24597c010ee81bc395e3437d63a995d5df3b8f29efd3e0a39444caa417f2f', 'r22/adaptation_index.json': 'c47a579d625fdcd6779bf2a201b11a40c380bef6caa413508a1a3036efd79f4a', 'r22/adaptation_labels.json': '5a292f15adfd30895bcc4d6d534773415045dc3132c444721a3427897bdaaa7a', 'r22/data_manifest.json': '93b2543f1d967d89e6b0d45429ea55735f51de7d2d816a4afa4256db97c971cb', 'r22/pretrain_candidate_keys.json': '6e650b7f4176a81f57881c4ab19b28d3e78cdc14f48cac8622af75f0016afe5d', 'r22/pretrain_labels.json': '4b78a862b4bd67ec35a0fd8cdf0bfa2c1442a7984328dd3b19abc186695833fd', 'r22/pretrain_pools.json': 'd9a7b68fbf3e8f21daef5ea06363d604c9d304f00d24aff5a8f5b637354e074c', 'r22/pretrain_queries.parquet': '4953b52c151ec861bf6eb0b0b2d9911a77f6e7c367f2728d52a1fb8210288799', 'r22_code/frozen_base.py': 'c9953c4a9bb654b8ed18f80bab5d006eca005d3ab838573a3c0cea164a273ae5', 'r22_code/model.py': '557b9e10b11fa817a94d9450cc310b9d77417f78fdd57b8e73540cda635abde7', 'r22_code/PROTOCOL.txt': '7a58501b9c3a1a7108665452da0ff86faadcf0b8d2cde1d69880f56d3fd8617c', 'r22_code/train.py': 'f4d82e5938665f831149dffe3439a15593364ee0668cc24a76279ee701d7f6c1'}
"""Content-pinned loader for either an intact ZIP or Kaggle's expanded dataset mount."""
def install_payload(source,payload,manifest):
    assert hashlib.sha256((source/'launch_manifest.json').read_bytes()).hexdigest()==PINNED_INPUT_MANIFEST_SHA
    assert manifest['files']['runtime_assets.zip']==PINNED_ARCHIVE_SHA
    payload.mkdir(parents=True,exist_ok=True);checked=0
    for name,digest in manifest['files'].items():
        if name=='runtime_assets.zip':continue
        assert Path(name).name==name and hashlib.sha256((source/name).read_bytes()).hexdigest()==digest,name
        shutil.copyfile(source/name,payload/name);checked+=1
    shutil.copyfile(source/'launch_manifest.json',payload/'launch_manifest.json')
    archive=source/'runtime_assets.zip'
    if archive.is_file():
        assert hashlib.sha256(archive.read_bytes()).hexdigest()==PINNED_ARCHIVE_SHA
        with zipfile.ZipFile(archive) as z:
            assert set(z.namelist())==set(ASSET_HASHES)
            for name in z.namelist():assert not Path(name).is_absolute() and '..' not in Path(name).parts
            z.extractall(payload)
        mode='intact_archive'
    else:
        expanded=source/'runtime_assets';assert expanded.is_dir(),'No archive or expanded runtime_assets directory'
        for name,digest in ASSET_HASHES.items():
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            src=expanded/name;assert src.is_file() and hashlib.sha256(src.read_bytes()).hexdigest()==digest,name
            dst=payload/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
        mode='kaggle_expanded_archive'
    for name,digest in ASSET_HASHES.items():assert hashlib.sha256((payload/name).read_bytes()).hexdigest()==digest,name
    return dict(status='PASS',mode=mode,flat_files_checked=checked,archive_members_checked=len(ASSET_HASHES),source_manifest_sha256=PINNED_INPUT_MANIFEST_SHA,all_content_hashes_preserved=True)


def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2))
def stage(name,args,maximum):
    remaining=DEADLINE-time.monotonic();assert remaining>120,'Global budget exhausted';limit=min(maximum,remaining-60);begin=time.monotonic();print('STAGE START',name,'limit_seconds',limit,flush=True)
    save(ROOT/'pipeline_state.json',dict(stage=name,status='RUNNING',elapsed=time.monotonic()-START,completed=times))
    with (ROOT/(name+'.log')).open('w') as log:
        p=subprocess.Popen([sys.executable,'-u',*map(str,args)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy());tail0=''
        while p.poll() is None:
            try:p.wait(timeout=min(30,max(.1,limit-(time.monotonic()-begin))))
            except subprocess.TimeoutExpired:
                if time.monotonic()-begin>=limit:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=15)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                    raise TimeoutError(name+' budget exceeded; no retry')
                with (ROOT/(name+'.log')).open('rb') as f:f.seek(0,2);size=f.tell();f.seek(max(0,size-2500));tail=f.read().decode(errors='replace')
                last=' | '.join(tail.splitlines()[-3:])[-900:]
                if last!=tail0:print('PROGRESS',name,round((time.monotonic()-begin)/60,1),'min',last,flush=True);tail0=last
    if p.returncode:
        print((ROOT/(name+'.log')).read_text(errors='replace')[-12000:],flush=True);raise RuntimeError(name+' failed '+str(p.returncode))
    times[name]=time.monotonic()-begin;print('STAGE COMPLETE',name,times[name],flush=True)
def main():
    global DEADLINE
    ROOT.mkdir(exist_ok=True);os.chdir(ROOT)
    markers=list(Path('/kaggle/input').rglob('launch_manifest.json'));marker=next(p for p in markers if read(p).get('experiment')=='R21-CONFIRM-THEN-R22')
    manifest=read(marker);source=marker.parent;payload=ROOT/'payload'
    mount=install_payload(source,payload,manifest);save(ROOT/'payload_mount_audit.json',mount);print('PAYLOAD VERIFIED',json.dumps(mount),flush=True)
    repair_marker=next(p for p in Path('/kaggle/input').rglob('recovery_manifest.json') if hashlib.sha256(p.read_bytes()).hexdigest()=='4dcb0481fd39192c982888de651c3020ce716f6c36a8171e7f4ade348a4fc29b')
    repair=read(repair_marker)
    assert repair['original_input_manifest_sha256']==PINNED_INPUT_MANIFEST_SHA
    for rel,digest in repair['files'].items():
        assert not Path(rel).is_absolute() and '..' not in Path(rel).parts
        src=repair_marker.parent/rel;assert hashlib.sha256(src.read_bytes()).hexdigest()==digest,rel
        dst=payload/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    os.environ['R21_RECOVERY_ROOT']=str(payload/'recovery_cache')
    save(ROOT/'recovery_mount_audit.json',dict(status='PASS',manifest_sha256=hashlib.sha256(repair_marker.read_bytes()).hexdigest(),files_checked=len(repair['files']),prior_failed_version=2))
    print('RECOVERY PAYLOAD VERIFIED',len(repair['files']),'files',flush=True)
    os.environ['PYTHONPATH']=str(payload)+os.pathsep+os.environ.get('PYTHONPATH','')
    save(ROOT/'pipeline_identity.json',dict(input_manifest_sha256=hashlib.sha256(marker.read_bytes()).hexdigest(),kernel_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),started_unix=time.time(),auto_sequence_authorized=True,competition_submission=False))
    stage('00_public_preflight',[payload/'preflight_gpu.py',payload],900)
    stage('00a_recovery_preflight',[payload/'recovery.py',payload],300)
    stage('01_signal_and_training_preflight',[payload/'preflight_pipeline.py',payload,ROOT/'checks'],300)
    stage('01b_training_path_preflight',[payload/'preflight_training_path.py',payload,ROOT/'training_path_preflight'],600)
    stage('02_public_baseline',[payload/'public_adapter.py',payload],14400)
    assert read(ROOT/'r10_baseline_integrity.json')['status']=='PASS'
    if (ROOT/'submission.csv').exists():(ROOT/'submission.csv').rename(ROOT/'benchmark_baseline_only.csv')
    stage('03_new_signal_features',[payload/'make_features.py','--queries',payload/'queries.parquet','--baseline',ROOT/'r10_baseline_0479.csv','--library',ROOT/'neural_candidate_features.parquet','--engine',payload/'engine','--work',ROOT/'new_features'],1800)
    stage('04_r21_confirmation',[payload/'confirm.py',payload,ROOT],900)
    decision=read(ROOT/'r21_decision.json');assert decision['status']=='AUDITED_SIGNAL_DECISION' and decision['allow_r22_start']
    DEADLINE=min(DEADLINE,time.monotonic()+5400)
    print('R22 STARTING AFTER AUDITED R21 DECISION; estimated30-90min, remaining_seconds',int(DEADLINE-time.monotonic()),flush=True)
    # Build original candidate pools for frozen research baseline, without query labels.
    bw=ROOT/'pretrain_base';bw.mkdir(exist_ok=True);pools=read(payload/'r22/pretrain_pools.json');(bw/'r10_candidate_context.json').write_text('{}')
    with (bw/'r10_baseline_0479.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['molecule_id','smiles']);w.writerows((mid,';'.join(ss)) for mid,ss in pools.items() if ss)
    inp=bw/'input';inp.mkdir(exist_ok=True);shutil.copyfile(payload/'r22/pretrain_queries.parquet',inp/'queries.parquet')
    stage('05_r22_pack',[payload/'pack_inference.py',inp,bw],1800)
    stage('06_r22_physical',[payload/'physical_gpu.py',bw/'r10_features'],900)
    stage('07_r22_frozen_base',[payload/'r22_code/frozen_base.py',payload,bw],1800)
    stage('08_r22_training_features',[payload/'make_features.py','--queries',payload/'r22/pretrain_queries.parquet','--baseline',bw/'pretrain_baseline.csv','--engine',payload/'engine','--work',ROOT/'pretrain_features'],1800)
    stage('09_r22_training_and_test',[payload/'r22_code/train.py',payload,ROOT],5400)
    save(ROOT/'pipeline_complete.json',dict(status='COMPLETE',elapsed_seconds=time.monotonic()-START,times=times,r21_mode=decision['r22_mode'],r22_status=read(ROOT/'r22_results/evaluation.json')['status'],competition_submission=False))
    save(ROOT/'pipeline_state.json',dict(status='COMPLETE',times=times));print('R21 AND R22 COMPLETE',read(ROOT/'pipeline_complete.json'),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        ROOT.mkdir(exist_ok=True);save(ROOT/'pipeline_failure.json',dict(error=repr(e),traceback=traceback.format_exc(),times=times,elapsed_seconds=time.monotonic()-START));raise
