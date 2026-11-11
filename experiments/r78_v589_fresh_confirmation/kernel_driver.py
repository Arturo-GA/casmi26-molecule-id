"""R78 Kaggle control. Anonymous queries and prelocked generator proposals only."""
import os,sys,hashlib,json,shutil,base64,zlib,ast
from pathlib import Path
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS'):
    os.environ[n]='1'
os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONHASHSEED='0',MPLBACKEND='Agg')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def seal(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def once(s,a,b):
    assert s.count(a)==1,repr(a)
    return s.replace(a,b)
def prep_runner(patch,original):
    s=patch(original)
    s=once(s,'from engine2_resume import make_resume_cell32','from engine2_mask import patch_engine_cell as make_resume_cell32')
    pos="        if i==34:"
    original_check='assert processed <= set(map(str, eng))'
    checked="assert set(eng)=={r['query_id'] for r in json.load(open('/kaggle/working/r68_engine2_mask.json'))['record_checks'] if r['candidates']>0}\n    eng={mid:eng.get(mid,dict(smiles=[],keys=[])) for mid in processed}"
    s=once(s,pos,"        if i==50:\n            code=code.replace("+repr(original_check)+","+repr(checked)+")\n"+pos)
    s=once(s,"'Engine2 explicitly reused from one sealed R69 producer; not recomputed'","'Engine2 freshly computed on this R78 cohort, no cache'")
    s=s.replace("R69 fresh40","R78 fresh40").replace("cell50 unchanged because sealed Engine2 covers all40 nonempty queries","cell50 audit retains legitimate empty records")
    compile(s,'r78_runner.py','exec')
    return s
def prepare_cell(i,s):
    if i==6:
        needle="assert COMP is not None, 'Attach the competition data (enveda-CASMI26-molecule-id-mass-spectra)'"
        return once(s,needle,needle+"\nCOMP=Path(os.environ['R61_COMP'])")
    if i==15:
        return once(s,"_hits.append(_p)","if 'casmi26-scorer-train-v80' in _p.parts: _hits.append(_p)")
    if i==21:
        needle="for s in lotus_by_mid.get(str(mid), []):"
        return once(s,needle,needle+"\n                if R78_MASK.forbidden(str(s)): continue")
    if i==24:
        return once(s,'    _apex_extlib_overlay()',"    _apex_extlib_overlay(str(ROOT),str(R78_EXT))")
    return s
def lookup_input(INPUT,slug,name):
    f=[p for p in INPUT.rglob(name) if slug in p.parts];assert f,(slug,name)
    return min(f,key=lambda p:(len(p.parts),str(p)))
def ext_slice(INPUT,ext,comp,mask):
    import numpy as np,pandas as pd
    q=pd.read_parquet(comp/'test.parquet').precursor_mz.to_numpy()
    def window(x):
        ok=np.zeros(len(x),bool)
        for v in q: ok|=np.abs(x-v)<=v*.00001+.0020001
        return ok
    (ext/'mass-spectra').mkdir(parents=True);(ext/'mass-spectra/test.parquet').symlink_to(comp/'test.parquet')
    h=lookup_input(INPUT,'casmi26-extlib','ext_meta.parquet')
    meta=pd.read_parquet(h)
    masses=h.parent/'ext_mass.parquet'
    if masses.is_file(): meta['exact_mass']=pd.read_parquet(masses).exact_mass.to_numpy()
    ix=window(meta.precursor_mz.to_numpy(dtype=float))
    if 'exact_mass' in meta:ix&=meta.exact_mass.to_numpy(dtype=float)>0
    slim=meta[ix].copy();removed=len(slim)
    slim=slim[[not mask.forbidden(str(r.normalized_smiles),str(getattr(r,'inchikey14',''))) and not any('nist' in str(v).lower() for v in r) for r in slim.itertuples(index=False)]] if len(slim) else slim
    hi=ext/'hata';hi.mkdir();slim.reset_index(drop=True).to_parquet(hi/'ext_meta.parquet',index=False)
    if 'exact_mass' in slim:slim[['exact_mass']].reset_index(drop=True).to_parquet(hi/'ext_mass.parquet',index=False)
    for n in ['ext_mz.npy','ext_in.npy']:
        np.save(hi/n,np.load(h.parent/n,mmap_mode='r')[slim.index.to_numpy()])
    p=lookup_input(INPUT,'casmi-2026-spectral-library-massbankharmonized','spectra.parquet')
    m=pd.read_parquet(p,columns=['smiles','exact_mass','ion_mode','mzs','intensities','is_casmi_subset'])
    sign=np.where(m.ion_mode.astype(str).str.lower().str.contains('pos'),1,-1)
    avail=m[window(m.exact_mass.to_numpy(dtype=float)+1.007276*sign)&~m.is_casmi_subset.astype(bool)].copy()
    keep=avail.smiles.map(lambda s:isinstance(s,str) and not mask.forbidden(s)).astype(bool)
    bi=ext/'massbank';bi.mkdir();avail[keep].to_parquet(bi/'spectra.parquet',index=False)
    return dict(hata=len(slim),massbank=int(keep.sum()),excluded_hata=removed-len(slim),excluded_massbank=len(avail)-int(keep.sum()))
def main():
    import pandas as pd,numpy as np
    root=Path('/kaggle/working');INPUT=Path('/kaggle/input');os.chdir(root)
    packed=json.loads(zlib.decompress(base64.b64decode(PACK)))
    data=packed['data'];assert seal(data)=='9047bef0d18dd9fe98f2ed31b0ea7488fcef42161f010320c4f9739e0d3ab157'
    template=lookup_input(INPUT,'casmi26-r69-paired-consumer-inputs','reference_identity_lookup.parquet').parent
    manifest=read(template/'launch_manifest.json');payload=root/'r78_payload';payload.mkdir();comp=root/'r78_comp';comp.mkdir()
    mods=['component_mask.py','pubchem_mask.py','engine2_mask.py','sitecustomize.py','integration.py','legacy_mask.py','generation_patch.py','runner_patch.py','metric_key.py','bootstrap.py','engine1_weight_pins.json']
    for name in mods+['reference_identity_lookup.parquet']:
        assert sha(template/name)==manifest['files'][name],name
        if name.endswith('.parquet'):(payload/name).symlink_to(template/name)
        else:shutil.copyfile(template/name,payload/name)
    (payload/'reference_mask.json').write_text(json.dumps(data['mask']))
    (comp/'test.parquet').write_bytes(base64.b64decode(data['query']));(comp/'sample_submission.csv').write_text(data['sample'])
    (comp/'train.parquet').symlink_to(lookup_input(INPUT,'enveda-CASMI26-molecule-id-mass-spectra','train.parquet'))
    assert sha(comp/'test.parquet')=='59ebdf115e29e56b23fd509cb824534e45800629c8066dbdc2feacb7f8e09fbc'
    os.environ.update(R61_COMP=str(comp),R61_PAYLOAD=str(payload),R61_AUDIT_DIR=str(root),R68_PAYLOAD=str(payload),R68_MASK_AUDIT_DIR=str(root),R68_ARM='baseline_observer',
        CASMI_TEST_PATH=str(comp/'test.parquet'),CASMI_SAMPLE_PATH=str(comp/'sample_submission.csv'),PYTHONPATH=str(payload)+os.pathsep+os.environ.get('PYTHONPATH',''))
    sys.path.insert(0,str(payload))
    orig=(payload/'integration.py').read_text()
    orig=once(orig,"assert len(scope['te'])==137","assert len(scope['te'])==71")
    orig=once(orig,"assert set(map(str,scope.get('ENG',{})))==ids,'R69 Engine2 all40 prerequisite'","assert set(map(str,scope.get('ENG',{})))<=ids,'R78 foreign Engine2 query'")
    (payload/'integration.py').write_text(orig)
    original_nb=read(template/'public_0480.ipynb')
    assert sha(template/'public_0480.ipynb')=='dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
    cells={int(k):v for k,v in packed['cells'].items()}
    cells[12]=''.join(original_nb['cells'][11]['source'])
    assert all(hashlib.sha256(cells[int(i)].encode()).hexdigest()==h for i,h in packed['cell_hashes'].items())
    from bootstrap import verify_weights
    verify_weights(payload)
    from runner_patch import patched_runner
    from component_mask import RetrievalMask
    mask=RetrievalMask(payload)
    ext=root/'r78_ext'
    q=pd.read_parquet(comp/'test.parquet')
    assert len(q)==71 and q.molecule_id.nunique()==40
    pre=None
    for dataset,filename in [('casmi26-extlib','ext_meta.parquet'),('casmi-2026-spectral-library-massbankharmonized','spectra.parquet')]:
        lookup_input(INPUT,dataset,filename)
    prior=lookup_input(INPUT,'casmi26-pubchem-popularity-prior','pool_popularity.csv');assert sha(prior)==manifest['prior_full_sha256']
    for d,h in [('casmi26-scorer-train-v80',packed['v80']),('casmi-spectrum-model-v1',packed['public'])]:
        assert sha(lookup_input(INPUT,d,'final_model.pt'))==h
    scope={'__name__':'r78_v589','R78_MASK':mask,'R78_EXT':ext}
    print('R78_PREFLIGHT_PASS',len(q),pre,flush=True)
    for i in sorted(cells):
        if i==24:
            pre=ext_slice(INPUT,ext,comp,mask)
        code=prepare_cell(i,cells[i])
        print('R78_CELL_START',i,flush=True)
        exec(compile(code,'V589_cell_'+str(i),'exec'),scope)
        if i==6:
            scope['display']=scope['tiles']=scope['note']=lambda *a,**kw:None
            assert scope['RUN_PIPELINE'] and scope['IS_RERUN']
        if i==12:
            runner=prep_runner(patched_runner,scope['MODULES']['runner.py'])
            scope['MODULES']['runner.py']=runner;scope['MODULE_SHA256']['runner.py']=hashlib.sha256(runner.encode()).hexdigest()
        if i==13:
            old=scope['materialise_sources']
            def materialise():
                bundle=old()
                for n,d in scope['MODEL_PINS'].items():assert sha(Path(bundle)/n)==d,n
                return bundle
            scope['materialise_sources']=materialise
        if i==15:
            assert all(scope.get(k) for k in ('PIPELINE_DONE','NEURAL_OK','CONSENSUS_OK','OUTSIDERS_OK'))
            assert sha(root/'ours_bundle/final_model.pt')==packed['v80']
        print('R78_CELL_END',i,flush=True)
    from metric_key import metric_key
    ext_receipt=read(root/'apex_extlib_audit.json')
    assert ext_receipt['molecules']==40
    assert scope['MERGE_REPORT']['status']=='applied' and scope['MASS_REPORT']['status']=='on' and scope['MASS_LEAD_REPORT']['status']=='ran'
    assert not scope['PARALLAX_DIAGNOSTICS'].get('error') and not scope['PARALLAX_DIAGNOSTICS'].get('time_budget_exceeded')
    assert not pd.read_csv(root/'spectral_parallax_audit.csv').reason.fillna('').str.startswith('error').any()
    for name in ['neural_public','neural_ours','neural_candidate_features']:
        f=pd.read_parquet(root/(name+'.parquet'));assert f.molecule_id.nunique()==40 and f.neural_ok.all() and np.isfinite(f.neural_score).all()
    guard=read(root/'r68_frozen_recovery_check.json')
    assert guard['engine2']['remaining_forbidden']==guard['pubchem']['remaining_forbidden']==0
    tr=[json.loads(line) for line in (root/'r68_engine1_trace.jsonl').read_text().splitlines()]
    generated={t['query_id']:{metric_key(x['smiles']) for x in t['generated_proposals']} for t in tr}
    ev=pd.read_parquet(root/'frozen_candidate_evidence.parquet');conf=ev.groupby('molecule_id').library_max.max()
    base=pd.read_csv(root/'submission.csv',dtype=str,keep_default_na=False)
    assert base.molecule_id.tolist()==sorted(data['proposals'])
    output={}
    for mid,smiles in base.itertuples(index=False):
        orig=smiles.split(';');b=[metric_key(s) for s in orig];assert len(b)==len(set(b))==25 and all(b)
        assert all(k in generated[mid] or not mask.forbidden(s,k) for s,k in zip(orig,b))
        p=data['proposals'][mid];new=[k for k in p['strong'] if k not in b][:3] if p['donors']>=2 and conf[mid]<.9 else []
        output[mid]=dict(baseline=b,integrated=(b[:3]+new+b[3:])[:25],inserted=new,library_max=float(conf[mid]))
    report=dict(labels_used=False,number=40,query_sha=sha(comp/'test.parquet'),proposals_sha=seal(data['proposals']),extlib=ext_receipt,
        reference_slice=pre,engine2=guard['engine2_coverage'],control_predictions_sha=sha(root/'submission.csv'),rows=output,lock=seal(output))
    (root/'r78_predictions.json').write_text(json.dumps(report,separators=(',',':')))
    print('R78_PREDICTIONS_LOCKED',report['lock'],flush=True)
if __name__=='__main__':main()
