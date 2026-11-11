"""Freeze metadata-only bridge96 and complete-base execution package."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
PREV=HERE.parent/'r61_full_base_contract'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def replace_once(code,old,new):
    assert code.count(old)==1,old
    return code.replace(old,new)
def main():
    assert not(HERE/'BUILD.json').exists()
    assert read(PREV/'REPAIR_AUDIT.json')['status']=='PASS_COMPLETE_BASE_TECHNICAL_FIXTURE'
    assert shutil.disk_usage(ROOT).free>20*(1<<30)
    contract=read(PREV/'INPUT_CONTRACT.json');path=PREV/'inputs/queries_312.parquet'
    assert sha(path)==contract['files'][path.name]
    q=pd.read_parquet(path);smoke=set(contract['smoke_ids']);strata={}
    for mid,g in q.groupby('molecule_id',sort=False):
        if mid in smoke:continue
        modes=set(g.ionization_mode.str.lower())
        assert modes.issubset({'positive','negative'}),modes
        strata[mid]='both' if len(modes)==2 else next(iter(modes))
    assert len(strata)==300
    sizes={'both':32,'negative':4,'positive':60};selected=[];eligible={};roster=[]
    for group,n in sizes.items():
        ids=[m for m,k in strata.items() if k==group];eligible[group]=len(ids)
        ids.sort(key=lambda m:hashlib.sha256(('R61-bridge96-v1|'+m).encode()).hexdigest())
        assert len(ids)>=n
        for mid in ids[:n]:
            selected.append(mid);roster.append(dict(molecule_id=mid,stratum=group,
                stratum_population=len(ids),stratum_sample=n,query_weight=len(ids)/(300*n)))
    selected=sorted(selected);assert len(selected)==96 and not set(selected)&smoke
    q=q[q.molecule_id.isin(selected)].copy();q=q.sort_values(['molecule_id','spectrum_id'],kind='stable').reset_index(drop=True)
    up=HERE/'upload';up.mkdir(exist_ok=False);launch=HERE/'launch';launch.mkdir(exist_ok=False)
    prior=read(PREV/'upload_v2/launch_manifest.json')
    for name,h in prior['files'].items():
        assert sha(PREV/'upload_v2'/name)==h,name
        shutil.copyfile(PREV/'upload_v2'/name,up/name)
    q.to_parquet(up/'queries.parquet',index=False)
    pd.DataFrame({'molecule_id':selected,'smiles':['']*96}).to_csv(up/'sample.csv',index=False)
    shutil.copyfile(HERE/'PROTOCOL.txt',up/'BRIDGE_PROTOCOL.txt')
    prior_sha=read(PREV/'output_v2/r61_replay_check.json')['current_prior_full_sha256']
    adapter=(up/'public_adapter.py').read_text(encoding='utf-8')
    adapter=replace_once(adapter,'assert len(final)==12 and final.molecule_id.is_unique',
                         "assert len(final)==pins['n_queries'] and final.molecule_id.is_unique")
    needle="    source=payload/'public_0480.ipynb';assert sha(source)==SOURCE_SHA"
    prior_check="""    prior_paths=list(Path('/kaggle/input').rglob('pool_popularity.csv'))
    assert len(prior_paths)==1 and sha(prior_paths[0])==pins['prior_full_sha256'], 'Pinned documentation prior changed'
"""
    adapter=replace_once(adapter,needle,prior_check+needle)
    (up/'public_adapter.py').write_text(adapter,encoding='utf-8')
    manifest=dict(prior);manifest.update(utc=datetime.now(timezone.utc).isoformat(),
        experiment='R61-FULL-0480-MASKED-BRIDGE96',artifact_version=1,n_queries=96,n_spectra=len(q),
        prior_full_sha256=prior_sha,files={p.name:sha(p) for p in up.iterdir()},
        query_selection='stratified fixed hash; exclude12technical; no outcomes',labels_for_scoring_uploaded=False)
    (up/'launch_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    dmeta=read(PREV/'upload/dataset-metadata.json');dmeta.update(id='jarturo/casmi26-r61-bridge96-inputs',title='CASMI26 R61 Bridge96 Inputs')
    (up/'dataset-metadata.json').write_text(json.dumps(dmeta,indent=2)+'\n',encoding='utf-8')
    k=(PREV/'launch_v2/kernel.py').read_text(encoding='utf-8')
    k=replace_once(k,read(PREV/'GPU_BUILD_V2.json')['manifest_sha256'],sha(up/'launch_manifest.json'))
    k=replace_once(k,"'R61-FULL-0480-MASKED-SMOKE12'","'R61-FULL-0480-MASKED-BRIDGE96'")
    k=replace_once(k,'assert len(sample)==12',"assert len(sample)==manifest['n_queries']")
    k=replace_once(k,'queries.molecule_id.nunique()==12',"queries.molecule_id.nunique()==manifest['n_queries']")
    k=replace_once(k,'len(queries)==51',"len(queries)==manifest['n_spectra']")
    k=replace_once(k,'queries=12,spectra=51',"queries=manifest['n_queries'],spectra=manifest['n_spectra']")
    k=replace_once(k,'elapsed>=6600','elapsed>=12000').replace('budget6600s','budget12000s')
    needle="'r61_reference_main.json','r61_reference_engine2.json','v43_execution_receipt.json']"
    replacement="""'r61_reference_main.json','r61_reference_engine2.json','v43_execution_receipt.json',
        'frozen_candidate_evidence.parquet','effective_query_spectra.parquet','outsider_evidence.parquet',
        'outsider_neural_features.parquet','e004_candidate_inputs.json','submission_baseline0465.csv',
        'v43_mounted_input_hashes.json']"""
    k=replace_once(k,needle,replacement)
    (launch/'kernel.py').write_text(k,encoding='utf-8')
    meta=read(PREV/'launch_v2/kernel-metadata.json');meta.update(id='jarturo/casmi26-r61-masked-bridge96',title='CASMI26 R61 Masked Bridge96')
    meta['dataset_sources']=[d if d!='jarturo/casmi26-r61-full-base-fixture-inputs' else dmeta['id'] for d in meta['dataset_sources']]
    assert not meta['kernel_sources']
    (launch/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    for f in list(up.glob('*.py'))+[launch/'kernel.py']:compile(f.read_text(encoding='utf-8'),str(f),'exec')
    assert list(q.columns)==contract['columns'] and not {'smiles','formula','key','identity_group'}&set(q.columns)
    freeze=dict(utc=datetime.now(timezone.utc).isoformat(),status='FROZEN_BEFORE_PREDICTIONS',
        selected_ids=selected,strata_population=eligible,strata_sample=sizes,roster=roster,
        excluded_technical_ids=sorted(smoke),inference_columns=list(q.columns),query_sha256=sha(up/'queries.parquet'),
        protocol_sha256=sha(HERE/'PROTOCOL.txt'),targets_read=False,predictions_read=False,
        sealed_reserves_read=False,observed_development=True)
    (HERE/'PANEL_FREEZE.json').write_text(json.dumps(freeze,indent=2)+'\n',encoding='utf-8')
    report=dict(utc=datetime.now(timezone.utc).isoformat(),status='PREPARED_NOT_LAUNCHED',queries=96,spectra=len(q),
        strata_population=eligible,strata_sample=sizes,source_and_weights_unchanged=True,
        full_engines_execute=True,reference_mask_groups=312,
        manifest_sha256=sha(up/'launch_manifest.json'),kernel_sha256=sha(launch/'kernel.py'),
        metadata_sha256=sha(launch/'kernel-metadata.json'),panel_freeze_sha256=sha(HERE/'PANEL_FREEZE.json'),
        payload_bytes=sum(p.stat().st_size for p in up.iterdir()),estimated_hours=[2,3],hard_timeout_seconds=12600,
        trained=False,submission=False)
    (HERE/'BUILD.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
