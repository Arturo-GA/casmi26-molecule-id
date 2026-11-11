"""Rebuild all returned candidate features and mass matches independently on local CPU."""
import os,sys,json,hashlib,time
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;UP=HERE/'upload';sys.path.insert(0,str(UP))
import numpy as np,pandas as pd
from chemistry_runtime import candidate,clean

def main():
    start=time.monotonic();out=HERE/'output';rows=pd.read_parquet(out/'r29_student_scores.parquet').to_dict('records');query=pd.read_parquet(UP/'queries.parquet')
    targets={}
    for mid,g in query.groupby('molecule_id'):
        targets[mid]={int(r.collision_energy_ev[0]):clean(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz) for r in g.itertuples()}
    mol=[];frag=[];desc=[];weights=[];off=[0];info=[];cases=0
    for r in rows:
        f=candidate(r['smiles']);assert f['supported']==r['supported']
        if not f['supported']:continue
        w=[]
        for e in [20,40,60]:
            x=targets[r['molecule_id']][e];m=f['mass'];distance=abs(x[:,None]-m[None,:]);near=distance.argmin(1)
            ok=distance[np.arange(len(x)),near]<=np.maximum(.005,5e-6*np.maximum(x,m[near]));hit=np.zeros(len(m));hit[np.unique(near[ok])]=1
            w.append(hit/np.sqrt(max(1,len(x))));cases+=1
        assert len(f['mass'])==r['retained_ions']
        mol.append(f['molecular_fp']);frag.append(f['ion_fp']);desc.append(f['descriptors']);weights.append(np.stack(w,axis=1));off.append(off[-1]+len(f['mass']))
        info.append(dict(molecule_id=r['molecule_id'],smiles=r['smiles'],expected=float(r['r28_score']),seeds=list(map(float,r['seed_scores']))))
    path=HERE/'checks/numerical';path.mkdir(exist_ok=True)
    np.savez_compressed(path/'features.npz',mol=np.stack(mol),frag=np.concatenate(frag),desc=np.concatenate(desc),weights=np.concatenate(weights),offsets=np.array(off))
    (path/'expected.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    report=dict(status='FEATURES_REBUILT',seconds=time.monotonic()-start,candidates=len(info),independent_dense_matches=cases,confirmation_read=False)
    (path/'preparation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
