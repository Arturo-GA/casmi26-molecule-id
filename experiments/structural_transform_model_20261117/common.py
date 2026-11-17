"""TS03 data-only contracts. Evaluation labels are not opened here."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import hashlib,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
GATE=ROOT/'experiments/structural_transform_multiadduct_20261117/SUMMARY.json'
ARMS=('FULL','MASS_ACQUISITION','ASSOCIATION_CONTROL','COSINE_1TO1')
SEED=20261117
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)
def limits_module():
    sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
    import check_membership as limits
    limits.MEMORY_LIMIT=2*1024**3
    return limits
def controls():
    import ctypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True);kernel.GetCurrentProcess.restype=ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(),2)
    return limits_module().resource_limits()
def validate_gate(bundle):
    gate=read(GATE);assert gate.get('gate_pass') is True and gate.get('status')=='COMPLETE_GATE_PASS','Full multiadduct data gate has not passed'
    manifest=read(Path(bundle)/'bundle_manifest.json')
    assert manifest['source_gate_summary_sha256']==sha(GATE)
    for name,entry in manifest['files'].items():
        assert Path(name).name==name
        digest=entry['sha256'] if isinstance(entry,dict) else entry
        assert sha(Path(bundle)/name)==digest,'Bundle hash mismatch'
    return gate,manifest
class Inputs:
    def __init__(self,bundle):
        self.bundle=Path(bundle);self.gate,self.manifest=validate_gate(bundle)
        with np.load(self.bundle/'spectra.npz',allow_pickle=False) as z:
            for name in ('mz','intensity','mask','precursor','identity','acquisition','acquisition_meta','adduct_id','retained_intensity_fraction','original_peak_count'):
                setattr(self,name,z[name])
        with np.load(self.bundle/'identity_metadata.npz',allow_pickle=False) as z:
            self.component=z['component'];self.split=z['split'];self.role=z['role'];self.queries=np.sort(z['evaluation_queries'].astype(np.int32))
        n=len(self.component);v=len(self.mz)
        assert self.mz.shape==self.intensity.shape==self.mask.shape==(v,96)
        assert self.acquisition_meta.ndim==2 and self.acquisition_meta.shape[1]==15
        assert all(len(getattr(self,k))==v for k in ('precursor','identity','acquisition','adduct_id'))
        assert (self.identity>=0).all() and (self.identity<n).all() and np.isfinite(self.precursor).all() and (self.precursor>0).all()
        assert np.isfinite(self.mz).all() and np.isfinite(self.intensity).all() and (self.intensity>=0).all()
        assert (self.mask.sum(1)>0).all() and np.allclose((self.intensity*self.mask).sum(1),1,atol=1e-5)
        assert ((self.adduct_id>=0)&(self.adduct_id<7)).all()
        assert len(self.queries)==len(set(map(int,self.queries)))>=100
        assert ((self.split[self.queries]==1)&(self.role[self.queries]==2)).all()
        self.anchors=np.flatnonzero((self.split==1)&(self.role==1)).astype(np.int32)
        assert not set(self.anchors)&set(self.queries)
        assert not set(self.component[self.split==0])&set(self.component[self.split==1])
        self.node_views={};self.by_identity={}
        for view,(identity,acquisition) in enumerate(zip(self.identity,self.acquisition)):
            identity,acquisition=int(identity),int(acquisition)
            self.node_views.setdefault((identity,acquisition),[]).append(view)
            self.by_identity.setdefault(identity,set()).add(acquisition)
        self.mean_precursor={k:float(np.mean(self.precursor[views])) for k,views in self.node_views.items()}
        self.anchor_by_acq={};self.train_by_acq={}
        for (identity,acquisition) in self.node_views:
            if self.split[identity]==0:self.train_by_acq.setdefault(acquisition,[]).append(identity)
            elif self.role[identity]==1:self.anchor_by_acq.setdefault(acquisition,[]).append(identity)
        for mapping in (self.anchor_by_acq,self.train_by_acq):
            for a in mapping:mapping[a]=np.asarray(sorted(set(mapping[a])),np.int32)
        self.acq_adduct={}
        for a in np.unique(self.acquisition):
            ids=np.unique(self.adduct_id[self.acquisition==a]);assert len(ids)==1;self.acq_adduct[int(a)]=int(ids[0])
    def views_for_pair(self,a,b):
        for acq in sorted(self.by_identity[int(a)]&self.by_identity[int(b)]):
            for q in self.node_views[int(a),acq]:
                for r in self.node_views[int(b),acq]:yield q,r,acq,self.acq_adduct[acq]
    def bank_rows(self):
        for q in self.queries:
            refs=set()
            for acq in self.by_identity[int(q)]:refs.update(map(int,self.anchor_by_acq.get(acq,())))
            for r in sorted(refs):yield int(q),r
def metadata_block(inputs,a,b,acq):
    pa=inputs.mean_precursor[int(a),int(acq)];pb=inputs.mean_precursor[int(b),int(acq)]
    return int(acq),int(np.floor((pa+pb)/40)),int(np.floor(abs(pa-pb)/5))
def hash_sample(n,size=256):
    if n<=size:return np.arange(n,dtype=np.int64)
    with np.errstate(over='ignore'):
        z=np.arange(n,dtype=np.uint64)+np.uint64(SEED)
        z=(z^(z>>30))*np.uint64(0xbf58476d1ce4e5b9)
        z=(z^(z>>27))*np.uint64(0x94d049bb133111eb);z=z^(z>>31)
    return np.sort(np.argpartition(z,size-1)[:size])
