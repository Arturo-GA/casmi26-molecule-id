"""Synthetic CSR/cache and real administrative membership tests; no model outcomes."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,importlib.util,tempfile
from pathlib import Path
import numpy as np,pyarrow as pa,pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload'))
import mask_references as m
def main():
    assert not(HERE/'MASK_CHECKS.json').exists()
    rng=np.random.default_rng(61102);checks=0
    for n in (2,31,1025):
        for trial in range(6):
            counts=rng.integers(0,15,n);off=np.r_[0,np.cumsum(counts)];x=rng.normal(size=int(off[-1])).astype('float32');y=rng.random(int(off[-1])).astype('float32')
            keep=rng.random(n)>.6;keep[0]=True
            expected=np.concatenate([x[off[i]:off[i+1]] for i in np.flatnonzero(keep)])
            expected_y=np.concatenate([y[off[i]:off[i+1]] for i in np.flatnonzero(keep)])
            for inplace in (False,True):
                o,a,b=m.compact_arrays(off,x.copy(),y.copy(),keep,inplace)
                assert np.array_equal(a,expected) and np.array_equal(b,expected_y) and np.array_equal(np.diff(o),counts[keep]);checks+=1
    original=Path.cwd();folder=HERE/'checks';folder.mkdir(exist_ok=True)
    tmp=folder/'runtime_fixture_v1'
    tmp.mkdir(exist_ok=False)
    try:
        os.chdir(tmp);os.environ['R61_AUDIT_DIR']=str(Path(tmp)/'audit')
        m._lookup={'B0':'GROUP0','ALIAS0':'GROUP0','B1':'GROUP1','SAFE':'OTHER'};m._blocked={'GROUP0','GROUP1'}
        m._metric_aliases={};m._smiles_aliases={}
        smi=np.array(['B0','ALIAS0','B1','SAFE','SAFE'],dtype=object);off=np.arange(6,dtype='int64')*2
        lib=dict(smi=smi,ik=smi.copy(),off=off,mz=np.arange(10,dtype='float32'),it=np.arange(10,dtype='float32')/10,prec=np.arange(5),row_p=np.arange(5))
        pool={'smiles':smi.copy()};before=pool['smiles'].copy();res=m.mask_engine2(lib,pool)
        assert np.array_equal(pool['smiles'],before) and np.array_equal(res['mz'],np.arange(6,10,dtype='float32'))
        for name,extra in [('work',False),('extended',True)]:
            p=Path(name);p.mkdir()
            pq.write_table(pa.Table.from_pydict({'sid':np.arange(4),'smiles':['B0','ALIAS0','B1','SAFE']}),p/'train_structs.parquet')
            sid=np.array([0,1,2,3,3]+([0,3] if extra else []));size=len(sid)
            pq.write_table(pa.Table.from_pydict({'sid':sid,'n_clean':np.full(size,2,dtype='int32')}),p/'spec_meta.parquet')
            np.save(p/'spec_off.npy',np.arange(size+1,dtype='int64')*2);np.save(p/'spec_mz.npy',np.arange(size*2,dtype='float32'));np.save(p/'spec_it.npy',np.ones(size*2,dtype='float32'))
        state=dict(path='extended',base_rows=5,added=2,keys=2,error=None)
        m.mask_main_caches({'_EXTERNAL_REFERENCE_STATE':state})
        assert state['base_rows']==2 and state['added']==1 and state['keys']==1
        assert pq.read_table('extended/spec_meta.parquet').num_rows==3
    finally:
        os.chdir(original)
    # Real membership is read only, scoped to the aggregate administrative denylist.
    os.environ['R61_PAYLOAD']=str(HERE/'mask_inputs');m._lookup=None;m._blocked=None
    lookup,blocked=m.configuration();values=list(lookup)
    flags,seen,computed=m.blocked_smiles(values)
    assert seen==len(blocked)==312 and computed==0
    spec=json.loads((HERE/'mask_inputs/reference_mask.json').read_text())
    expected=np.array([lookup[s] in blocked or bool(set(spec['explicit_smiles_aliases'].get(hashlib.sha256(s.encode()).hexdigest(),[]))&blocked) for s in values])
    assert np.array_equal(flags,expected)
    report=dict(status='PASS_MASK_CONTRACTS',csr_cases=checks,reference_channels=['main','engine2','external'],candidate_pool_preserved=True,
        lookup_rows=len(values),blocked_rows=int(flags.sum()),groups_seen=seen,query_answers_accessed=False,sealed_reserves_read=False)
    (HERE/'MASK_CHECKS.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report))
if __name__=='__main__':main()
