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
    mass_columns=[]
    mass_avail=False
    if masses.is_file():
        aux=pd.read_parquet(masses)
        mass_columns=list(aux.columns)
        if 'exact_mass' in aux.columns:
            assert len(aux)==len(meta)
            meta['exact_mass']=aux['exact_mass'].to_numpy()
            mass_avail=True
    ix=window(meta.precursor_mz.to_numpy(dtype=float))
    if mass_avail:ix&=meta.exact_mass.to_numpy(dtype=float)>0
    slim=meta[ix].copy();removed=len(slim)
    slim=slim[[not mask.forbidden(str(r.normalized_smiles),str(getattr(r,'inchikey14',''))) and not any('nist' in str(v).lower() for v in r) for r in slim.itertuples(index=False)]] if len(slim) else slim
    hi=ext/'hata';hi.mkdir();slim.reset_index(drop=True).to_parquet(hi/'ext_meta.parquet',index=False)
    if mass_avail:slim[['exact_mass']].reset_index(drop=True).to_parquet(hi/'ext_mass.parquet',index=False)
    for n in ['ext_mz.npy','ext_in.npy']:
        np.save(hi/n,np.load(h.parent/n,mmap_mode='r')[slim.index.to_numpy()])
    p=lookup_input(INPUT,'casmi-2026-spectral-library-massbankharmonized','spectra.parquet')
    m=pd.read_parquet(p,columns=['smiles','exact_mass','ion_mode','mzs','intensities','is_casmi_subset'])
    sign=np.where(m.ion_mode.astype(str).str.lower().str.contains('pos'),1,-1)
    avail=m[window(m.exact_mass.to_numpy(dtype=float)+1.007276*sign)&~m.is_casmi_subset.astype(bool)].copy()
    keep=avail.smiles.map(lambda s:isinstance(s,str) and not mask.forbidden(s)).astype(bool)
    bi=ext/'massbank';bi.mkdir();avail[keep].to_parquet(bi/'spectra.parquet',index=False)
    return dict(mass_columns=mass_columns,applied_exact_mass=mass_avail,hata=len(slim),massbank=int(keep.sum()),excluded_hata=removed-len(slim),excluded_massbank=len(avail)-int(keep.sum()))
def main():
    import subprocess, io,contextlib
    import pandas as pd,numpy as np
    root=Path('/kaggle/working');INPUT=Path('/kaggle/input');os.chdir(root)
    z=json.loads(zlib.decompress(base64.b64decode(PACK)))
    assert seal(z)==EXPECTED
    d=z['data'];assert seal(d)=='9047bef0d18dd9fe98f2ed31b0ea7488fcef42161f010320c4f9739e0d3ab157'
    wheels=[p for p in INPUT.rglob('*.whl') if 'rdkit-2026-3-3-wheel' in p.parts and 'rdkit-2026.3.3' in p.name.lower() and ('cp'+str(sys.version_info.major)+str(sys.version_info.minor)) in p.name.lower()]
    assert wheels,[str(p) for p in INPUT.rglob('*rdkit*.whl')]
    subprocess.run([sys.executable,'-m','pip','install','--no-deps','--no-index',str(wheels[0])],check=True)
    import rdkit
    assert rdkit.__version__=='2026.03.3',rdkit.__version__
    template=lookup_input(INPUT,'casmi26-r69-paired-consumer-inputs','reference_identity_lookup.parquet').parent
    manifest=read(template/'launch_manifest.json');payload=root/'mask';payload.mkdir()
    for name in ['component_mask.py','metric_key.py','reference_identity_lookup.parquet']:
        assert sha(template/name)==manifest['files'][name]
        (payload/name).symlink_to(template/name)
    (payload/'reference_mask.json').write_text(json.dumps(d['mask']))
    sys.path.insert(0,str(payload))
    from component_mask import RetrievalMask
    from metric_key import metric_key
    mask=RetrievalMask(payload);ext=root/'ext';comp=root/'queries';comp.mkdir()
    (comp/'test.parquet').write_bytes(base64.b64decode(d['query']))
    assert sha(comp/'test.parquet')=='59ebdf115e29e56b23fd509cb824534e45800629c8066dbdc2feacb7f8e09fbc'
    (root/'submission.csv').write_bytes(base64.b64decode(z['csv']));assert sha(root/'submission.csv')==z['baseline_pre_ext_sha']
    pd.DataFrame(z['confidence'].items(),columns=['molecule_id','library_max']).to_parquet(root/'frozen_candidate_evidence.parquet',index=False)
    pre=ext_slice(INPUT,ext,comp,mask);print('R78_SOURCE_RECEIPT',json.dumps(pre),flush=True)
    assert pre['hata']+pre['massbank']>0
    src=z['apex'];assert hashlib.sha256(src.encode()).hexdigest()==z['apex_sha']
    src=once(src,'    _apex_extlib_overlay()',"    _apex_extlib_overlay(str(ROOT),str(R78_EXT))")
    logs=io.StringIO()
    with contextlib.redirect_stdout(logs):exec(compile(src,'V589_native_cell24','exec'),dict(ROOT=root,R78_EXT=ext))
    log=logs.getvalue();print(log,flush=True)
    assert 'loading error:' not in log and 'SUCCESS:' in log and 'Total references after Source B:' in log
    receipt=read(root/'apex_extlib_audit.json');assert receipt['molecules']==40
    rows={}
    base=pd.read_csv(root/'submission.csv',dtype=str,keep_default_na=False)
    assert base.molecule_id.tolist()==sorted(d['proposals'])
    for mid,smiles in base.itertuples(index=False):
        orig=smiles.split(';');b=[metric_key(s) for s in orig]
        assert len(b)==len(set(b))==25 and all(b),('deduplication',mid,len(set(b)))
        assert all(k in z['generated'][mid] or not mask.forbidden(s,k) for s,k in zip(orig,b)),('forbidden',mid)
        p=d['proposals'][mid];lib=z['confidence'][mid]
        new=[k for k in p['strong'] if k not in b][:3] if p['donors']>=2 and lib<.9 else []
        rows[mid]=dict(baseline=b,integrated=(b[:3]+new+b[3:])[:25],inserted=new,library_max=lib)
    report=dict(labels_used=False,number=40,query_sha=sha(comp/'test.parquet'),proposals_sha=seal(d['proposals']),extlib=receipt,
        reference_slice=pre,engine2=z['engine2'],core_v43_sha=z['core_v43_sha'],pre_ext_sha=z['baseline_pre_ext_sha'],trace_sha=z['trace_sha'],
        control_predictions_sha=sha(root/'submission.csv'),rows=rows,lock=seal(rows))
    (root/'r78_predictions.json').write_text(json.dumps(report,separators=(',',':')))
    print('LOCK',report['lock'],flush=True)
if __name__=='__main__': main()
