import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r34_common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
start=time.monotonic();prep=read(HERE/'prepared.json');(HERE/'checks').mkdir(exist_ok=True)
for name,h in prep['source_pins'].items():assert sha(ROOT/name)==h,name
for name,h in prep['files'].items():assert sha(HERE/name)==h,name
meta=pd.read_parquet(HERE/'inputs/metadata.parquet');role=np.load(HERE/'inputs/identity_role.npy')
fit=np.load(HERE/'inputs/fit_ids.npy');internal=np.load(HERE/'inputs/internal_ids.npy');dev=np.load(HERE/'inputs/development_ids.npy')
for a,b in [(fit,internal),(fit,dev),(internal,dev)]:
    for field in ['key','identity_group','scaffold_group']:assert not set(meta.iloc[a][field])&set(meta.iloc[b][field])
fp=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r');mol=np.load(R32/'data/molecule.npy',mmap_mode='r')
lengths=np.diff(np.load(R32/'data/offsets.npy',mmap_mode='r'));pairs=np.load(HERE/'inputs/train_pairs.npy',mmap_mode='r')
neg=np.load(HERE/'inputs/train_negatives.npy',mmap_mode='r');formulas=meta.formula.to_numpy();checked=0
for epoch in range(8):
    owners=mol[pairs[epoch,:,0]];assert np.array_equal(owners,mol[pairs[epoch,:,1]]) and np.array_equal(np.sort(owners),fit)
    assert (role[owners]==0).all();bounds=np.load(HERE/f'inputs/train_boundaries_{epoch}.npy')
    assert bounds[0]==0 and bounds[-1]==len(fit) and (np.diff(bounds)>0).all()
    for lo,hi in zip(bounds[:-1],bounds[1:]):
        blocks=((lengths[pairs[epoch,lo:hi]]+127)//128).sum()
        assert hi-lo==1 or (hi-lo<=16 and blocks<=128)
    for lo in range(0,len(fit),4096):
        selected=neg[epoch,lo:lo+4096];q=owners[lo:lo+4096];valid=selected>=0;safe=np.maximum(selected,0)
        assert (role[selected[valid]]==0).all() and not ((selected==q[:,None])&valid).any()
        assert ((formulas[safe]==formulas[q,None])|~valid).all()
        assert not (np.all(fp[safe]==fp[q,None,:],axis=-1)&valid).any()
        s=np.sort(selected,axis=1);assert not ((s[:,1:]==s[:,:-1])&(s[:,1:]>=0)).any();checked+=int(valid.sum())
stats=read(HERE/'inputs/target_statistics.json');y=np.unpackbits(fp[fit],axis=1);freq=(y.sum(0)+.5)/(len(fit)+1)
np.testing.assert_allclose(stats['fp_frequency'],freq,rtol=1e-14);del y
properties=np.load(R32/'data/properties_train.npy',mmap_mode='r')
np.testing.assert_allclose(stats['property_mean'],np.log1p(properties[fit]).mean(0),rtol=1e-7)
for name,owners in [('internal',internal),('development',dev)]:
    p=np.load(HERE/f'inputs/{name}_pairs.npy');assert np.array_equal(mol[p[:,0]],owners) and np.array_equal(mol[p[:,1]],owners)
    for q,pool in zip(owners,read(HERE/f'inputs/{name}_pools.json')):
        assert int(q) in pool and (formulas[pool]==formulas[q]).all()
        if name=='internal':assert (role[pool]<2).all() and (role[pool]>=0).all()
# Technical overfit: four formulas, two real identities per formula, reciprocal rivals.
positions={int(m):j for j,m in enumerate(mol[pairs[0,:,0]])};short=[m for m in fit if lengths[pairs[0,positions[int(m)]]].sum()<=800]
groups={}
for m in short:groups.setdefault(str(formulas[m]),[]).append(int(m))
chosen=[];peer=[]
for formula in sorted(groups,key=lambda f:hashlib.sha256(('R34technical:'+f).encode()).hexdigest()):
    group=groups[formula]
    if len(group)<2:continue
    left=group[0];right=next((m for m in group[1:] if not np.array_equal(fp[left],fp[m])),None)
    if right is None:continue
    chosen.extend([left,right]);peer.extend([right,left])
    if len(chosen)==8:break
assert len(chosen)==8
pos=np.array([positions[m] for m in chosen]);negative=np.full((8,8),-1,np.int32)
for j,(m,rival) in enumerate(zip(chosen,peer)):
    others=[int(v) for v in neg[0,pos[j]] if v>=0 and v!=rival];selection=[rival]+others[:7];negative[j,:len(selection)]=selection
np.save(HERE/'checks/technical_pairs.npy',pairs[0,pos]);np.save(HERE/'checks/technical_negatives.npy',negative)
save(HERE/'checks/technical_manifest.json',dict(fit_identities=chosen,reciprocal_pairs=4,selection_uses_only_fit_metadata=True,
    pairs_sha256=sha(HERE/'checks/technical_pairs.npy'),negatives_sha256=sha(HERE/'checks/technical_negatives.npy')))
result=dict(status='PASS_R34_INPUT_AUDIT',utc=utc(),seconds=time.monotonic()-start,source_hashes=len(prep['source_pins']),
    input_hashes=len(prep['files']),negative_targets_checked=checked,fit_identities=len(fit),scaffold_overlap=False,
    target_statistics_fit_only=True,technical_reciprocal_pairs=4,confirmation_access=False)
save(HERE/'checks/input_audit.json',result);print(json.dumps(result,indent=2))
