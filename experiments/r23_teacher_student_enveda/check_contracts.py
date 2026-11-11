"""Meaningful reference-exclusion and blind-data contract fixtures; no real answers."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,sys,tempfile
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import mask_references as m

def run_checks(folder):
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(23001);checked=0
    for n in (1,2,17,101,1000):
        for trial in range(8):
            counts=rng.integers(0,20,n);off=np.r_[0,np.cumsum(counts)];x=rng.normal(size=int(off[-1])).astype('float32');y=rng.random(int(off[-1])).astype('float32');keep=rng.random(n)>.4;keep[0]=True
            expected_x=np.concatenate([x[off[i]:off[i+1]] for i in np.flatnonzero(keep)]);expected_y=np.concatenate([y[off[i]:off[i+1]] for i in np.flatnonzero(keep)])
            for inplace in (False,True):
                a,b,c=m.compact_arrays(off,x.copy(),y.copy(),keep,inplace)
                assert np.array_equal(b,expected_x) and np.array_equal(c,expected_y) and np.array_equal(np.diff(a),counts[keep]);checked+=1
    prior=(m._lookup,m._blocked,os.environ.get('R23_AUDIT_DIR'));cwd=Path.cwd()
    try:
        m._lookup={f'B{i:03d}':f'KEY{i:03d}' for i in range(100)}|{'SAFE':'SAFEKEY'}
        m._blocked={hashlib.sha256(f'KEY{i:03d}'.encode()).hexdigest() for i in range(100)}
        os.environ['R23_AUDIT_DIR']=str(folder/'audit');os.chdir(folder)
        smi=np.array([f'B{i:03d}' for i in range(100)]+['SAFE']*200,dtype=object);count=2*np.ones(300,dtype='int64');off=np.r_[0,np.cumsum(count)];mz=np.arange(600,dtype='float32');it=mz/600
        library=dict(smi=smi,ik=smi.copy(),off=off,mz=mz.copy(),it=it.copy(),prec=np.arange(300,dtype=float),nm=np.arange(300,dtype=float),pol=np.ones(300,dtype='int8'),tims=np.zeros(300,bool),row_p=np.r_[np.arange(100),np.full(200,100)])
        pool=dict(smiles=np.array([f'B{i:03d}' for i in range(100)]+['SAFE'],dtype=object));original_pool=pool['smiles'].copy()
        masked=m.mask_engine2(library,pool);assert len(masked['smi'])==200 and np.array_equal(pool['smiles'],original_pool)
        assert np.array_equal(masked['mz'],mz[200:]) and np.array_equal(masked['off'],np.arange(201)*2)
        for name,extra in [('work',False),('extended',True)]:
            p=Path(name);p.mkdir(exist_ok=True)
            pq.write_table(pa.Table.from_pylist([dict(sid=i,smiles=s) for i,s in enumerate(pool['smiles'])]),p/'train_structs.parquet')
            sid=np.r_[np.arange(100),np.full(200,100),[0,100] if extra else np.array([],int)];size=len(sid)
            pq.write_table(pa.Table.from_pydict(dict(sid=sid,n_clean=np.full(size,2,dtype='int32'))),p/'spec_meta.parquet')
            np.save(p/'spec_off.npy',np.arange(size+1,dtype='int64')*2);np.save(p/'spec_mz.npy',np.arange(size*2,dtype='float32'));np.save(p/'spec_it.npy',np.ones(size*2,dtype='float32'))
        state=dict(path='extended',base_rows=300,added=2,keys=2,error=None);m.mask_main_caches({'_EXTERNAL_REFERENCE_STATE':state})
        assert state['base_rows']==200 and state['added']==1 and state['keys']==1
        assert pq.read_table('extended/spec_meta.parquet').num_rows==201
        from metric_key import metric_key
        s='CC(=O)C';m._blocked={hashlib.sha256(metric_key(s).encode()).hexdigest()}
        mask,seen,computed=m.blocked_smiles(['CC(O)=C','CC(=O)C','CCCC']);assert mask.tolist()==[True,True,False] and seen==1 and computed==3
    finally:
        os.chdir(cwd);m._lookup,m._blocked=prior[:2]
        if prior[2] is None:os.environ.pop('R23_AUDIT_DIR',None)
        else:os.environ['R23_AUDIT_DIR']=prior[2]
    return dict(status='PASS',csr_cases=checked,engine2_pool_preserved=True,all_reference_channels_masked=True,tautomer_alias_check=True,labels_read=False)

if __name__=='__main__':
    result=run_checks(sys.argv[1]);Path(sys.argv[1],'contract_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
