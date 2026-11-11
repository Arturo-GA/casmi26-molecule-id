"""Read-only independent data, ranking, AP and permutation audit."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe_common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def tied_rank(scores,true):
    value=float(scores[true]);higher=sum(float(v)>value+1e-6 for v in scores)
    equal=sum(abs(float(v)-value)<=1e-6 for v in scores);assert equal
    positions=list(range(higher+1,higher+equal+1))
    return [sum(1/r for r in positions if r<=25)/equal,int(higher==0)/equal,
        sum(r<=3 for r in positions)/equal,sum(positions)/equal]

def threshold_ap(y,score):
    """Independent exact threshold definition, used on a deterministic label sample."""
    y=np.asarray(y,bool);den=y.sum();total=0.
    for threshold in np.unique(score[y]):
        retrieved=score>=threshold
        total+=(np.sum(y&(score==threshold))/den)*(y[retrieved].sum()/retrieved.sum())
    return float(total)

start=time.monotonic();cfg=read(HERE/'config.json');r=read(HERE/'evaluated.json')
freeze=read(HERE/'RUN_FREEZE.json');prepared=read(HERE/'prepared.json');predicted=read(HERE/'predicted.json')
for name,digest in {**freeze['files'],**predicted['files']}.items():assert sha(HERE/name)==digest,name
for name,digest in prepared['checkpoint_pins'].items():assert sha(R33/name)==digest,name
assert read(HERE/'checks/reader_cpu_replay.json')['status']=='PASS'
ids=np.load(HERE/'inputs/identities.npy');split=np.load(HERE/'inputs/split.npy');pairs=np.load(HERE/'inputs/pairs.npy')
meta=pd.read_parquet(HERE/'inputs/metadata.parquet');original=pd.read_parquet(R32/'data/training_identities.parquet')
assert np.array_equal(original.iloc[ids].key.to_numpy(),meta.key.to_numpy())
assert np.array_equal(meta.array_index.to_numpy(),ids) and np.array_equal(meta.probe_split.to_numpy(),split)
for left,right in [(0,1),(0,2),(1,2)]:
    for field in ['key','identity_group','scaffold_group']:assert not set(meta[split==left][field])&set(meta[split==right][field])
mol=np.load(R32/'data/molecule.npy',mmap_mode='r');role=np.load(R32/'data/role.npy',mmap_mode='r')
assert np.array_equal(mol[pairs[:,0]],ids) and np.array_equal(mol[pairs[:,1]],ids)
assert (role[pairs[split<2]]==0).all() and (role[pairs[split==2]]==1).all()
fp=np.load(HERE/'inputs/fingerprints.npy');props=np.load(HERE/'inputs/properties.npy')
poolfp=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r')
assert np.array_equal(fp,poolfp[ids]);assert np.array_equal(props,np.load(R32/'data/properties_train.npy',mmap_mode='r')[ids])
stats=read(HERE/'inputs/target_statistics.json');fitbits=np.unpackbits(fp[split==0],axis=1)
np.testing.assert_allclose(stats['fp_frequency'],(fitbits.sum(0)+.5)/(len(fitbits)+1),rtol=1e-14)
np.testing.assert_allclose(stats['property_mean'],np.log1p(props[split==0]).mean(0),rtol=1e-7)
np.testing.assert_allclose(stats['property_std'],np.maximum(np.log1p(props[split==0]).std(0),.05),rtol=1e-7)
conditions=np.load(R32/'data/conditions.npy',mmap_mode='r');adduct=np.load(R32/'data/adduct.npy',mmap_mode='r');instrument=np.load(R32/'data/instrument.npy',mmap_mode='r')
raw=np.zeros((len(ids),320),np.float32)
raw[:,:22]=np.concatenate([conditions[pairs],np.eye(11,dtype=np.float32)[adduct[pairs]],np.eye(5,dtype=np.float32)[instrument[pairs]]],axis=-1).mean(1)
np.testing.assert_array_equal(raw,np.load(HERE/'features/raw_acquisition.npy'))
mask=split==2;target=np.unpackbits(fp[mask],axis=1).astype(bool);devmeta=meta[mask].reset_index(drop=True);dev_ids=ids[mask]
perm=np.load(HERE/'inputs/development_permutation.npy');swappable=np.load(HERE/'inputs/development_swappable.npy')
assert np.array_equal(np.sort(perm),np.arange(len(perm))) and np.array_equal(perm!=np.arange(len(perm)),swappable)
assert (devmeta.formula.to_numpy()[perm]==devmeta.formula.to_numpy()).all()
def signature(pair):
    return sorted((int(adduct[i]),int(instrument[i]),int(conditions[i,3]),round(float(conditions[i,1])*20),
        round(float(conditions[i,2])*20),round(float(conditions[i,4])*3)) for i in pair)
signatures=[signature(p) for p in pairs[mask]]
assert all(signatures[i]==signatures[perm[i]] for i in np.flatnonzero(swappable))
pools=read(HERE/'inputs/formula_pools.json');ref=np.load(HERE/'evaluation/reference.npz');eligible=ref['eligible']
assert np.array_equal(eligible,np.array(list(map(len,pools)))>=2)
bits_pick=np.flatnonzero(ref['fp_reporting'])[::173];count_ranks=0;replay={}
all_arms=cfg['arms']+['frequency_prior'];frequency=np.array(stats['fp_frequency']);prior=np.log(frequency/(1-frequency))
for arm in all_arms:
    logits=np.broadcast_to(prior,target.shape) if arm=='frequency_prior' else np.load(HERE/f'predictions/{arm}_logits.npy',mmap_mode='r')
    v=np.load(HERE/f'evaluation/{arm}_per_identity.npz');saved_ap=np.load(HERE/f'evaluation/{arm}_fingerprint_ap.npy')
    for bit in bits_pick:np.testing.assert_allclose(threshold_ap(target[:,bit],logits[:,bit]),saved_ap[bit],atol=1e-13)
    log_losses=np.mean(np.logaddexp(0,-np.asarray(logits,dtype=float)*(2*target.astype(float)-1)),axis=1)
    np.testing.assert_allclose(log_losses,v['bce'],rtol=1e-12,atol=1e-12)
    ranks=[];swapped=[]
    for q,pool in enumerate(pools):
        true=pool.index(int(dev_ids[q]));assert (original.iloc[pool].formula==devmeta.iloc[q].formula).all()
        features=np.unpackbits(poolfp[pool],axis=1).astype(float)
        rank=tied_rank(features@np.asarray(logits[q],float),true);ranks.append(rank)
        swap=tied_rank(features@np.asarray(logits[perm[q]],float),true);swapped.append(swap)
    np.testing.assert_allclose(ranks,v['ranked'],rtol=1e-13,atol=1e-13)
    np.testing.assert_allclose(swapped,v['swapped'],rtol=1e-13,atol=1e-13)
    a=r['arms'][arm];m=np.mean(np.array(ranks)[eligible],axis=0)
    np.testing.assert_allclose(m[:3],[a['conditional']['mrr25'],a['conditional']['top1'],a['conditional']['top3']],atol=1e-13)
    np.testing.assert_allclose(np.nanmean(saved_ap),a['fp_macro_ap'],atol=1e-13)
    count_ranks+=2*len(ranks);replay[arm]=dict(rankings_replayed=2*len(ranks),ap_labels_replayed=len(bits_pick),proper_losses_replayed=len(log_losses))
    print('AUDITED',arm,flush=True)
gate=all(r['comparisons'][c]['fp_macro_ap_delta']>0 and r['comparisons'][c]['conditional_mrr_delta_ci95'][0]>0 for c in ['random','acquisition'])
assert (r['gate']=='STRUCTURAL_SIGNAL_ESTABLISHED_IN_DEVELOPMENT')==gate
result=dict(status='PASS_STRUCTURAL_PROBE_AUDIT',utc=utc(),seconds=time.monotonic()-start,
    frozen_artifacts=len(freeze['files'])+len(predicted['files']),partition_overlap=False,labels_aligned=True,
    raw_acquisition_features_verified=len(ids),permutation_acquisition_signatures_verified=int(swappable.sum()),
    total_rankings_replayed=count_ranks,arms=replay,gate=r['gate'],confirmation_access=False,
    development_used_for_hyperparameter_tuning=False,public_baseline_or_kaggle_score=False,free_disk_gib=disk())
save(HERE/'checks/results_audit.json',result)
print(json.dumps(result,indent=2))
