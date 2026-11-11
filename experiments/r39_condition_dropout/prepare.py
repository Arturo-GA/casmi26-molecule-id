import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r39_common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'prepared.json').exists();disk()
    r=read(R38/'COMPLETED_REVIEW.json');assert r['next_branch']=='CONDITION_DROPOUT_PAIRED_PILOT'
    state('PREPARING',active_process=True,pid=os.getpid())
    for name in ('inputs','models','evaluation','predictions','checks','cache'):(HERE/name).mkdir(exist_ok=True)
    meta=pd.read_parquet(R32/'data/training_identities.parquet')
    fit=np.load(R34/'inputs/fit_ids.npy');internal=np.load(R34/'inputs/internal_ids.npy');dev=np.load(R34/'inputs/development_ids.npy')
    choose=lambda rows,prefix,n:np.array(sorted(rows,key=lambda q:hashlib.sha256((prefix+'|'+str(meta.iloc[q].key)).encode()).hexdigest())[:n],np.int64)
    chosen=choose(fit,'R39-fit',32768);selected_internal=choose(internal,'R39-internal',1024)
    for a,b in ((chosen,internal),(chosen,dev),(internal,dev)):
        for field in ('key','identity_group','scaffold_group'):assert not set(meta.iloc[a][field])&set(meta.iloc[b][field])
    np.save(HERE/'inputs/fit_ids.npy',chosen)
    ix=np.array([i for i,q in enumerate(internal) if q in set(selected_internal)],np.int64)
    # Keep original evaluation ordering, while selection is by a fixed identity hash.
    np.save(HERE/'inputs/internal_indices.npy',ix);np.save(HERE/'inputs/internal_ids.npy',internal[ix])
    pairs=np.load(R34/'inputs/internal_pairs.npy')[ix];np.save(HERE/'inputs/internal_pairs.npy',pairs)
    lengths=np.diff(np.load(R32/'data/offsets.npy',mmap_mode='r'));np.save(HERE/'inputs/internal_bounds.npy',boundaries(pairs,lengths))
    mol=np.load(R32/'data/molecule.npy',mmap_mode='r');roles=np.load(R34/'inputs/identity_role.npy')
    original=np.load(R34/'inputs/train_pairs.npy',mmap_mode='r');neg=np.load(R34/'inputs/train_negatives.npy',mmap_mode='r')
    counts=[];mask_counts=[]
    for e in range(2):
        selected=np.flatnonzero(np.isin(mol[original[e,:,0]],chosen));p=original[e,selected];n=neg[e,selected]
        assert len(p)==32768 and np.array_equal(np.sort(mol[p[:,0]]),np.sort(chosen))
        assert np.array_equal(mol[p[:,0]],mol[p[:,1]]) and (roles[mol[p[:,0]]]==0).all()
        assert (roles[n[n>=0]]==0).all()
        masks=np.random.default_rng(39039+e).integers(0,4,len(p),dtype=np.int8)
        b=boundaries(p,lengths);counts.append(len(b)-1);mask_counts.append(np.bincount(masks,minlength=4).tolist())
        for name,array in [('pairs',p),('negatives',n),('bounds',b),('modes',masks),('ids',mol[p[:,0]])]:np.save(HERE/f'inputs/train_{e}_{name}.npy',array)
    cfg=dict(seed=39039,arms=ARMS,identity_epochs=2,fit_identities=32768,view_presentations_per_arm=131072,
        optimizer=dict(lr=.00005,weight_decay=.01,foreach=False),min_lr=.00001,warmup_fraction=.05,gradient_clip=1.,
        ranking_weight=.1,ranking_temperature=10.,cpu_threads=1,gpu_cap_gib=6,dtype='float32',tf32=False,
        selection='maximum mean internal open MRR original/hide_both, clean MRR >= initial-.01; epoch0 eligible',
        max_training_hours=2,checkpoint_every_steps=500,external_fusion_alpha=.10,bootstrap_seed=39039,bootstrap_samples=5000)
    save(HERE/'config.json',cfg)
    keys=read(R35/'ranking/identity_keys.json');lookup={k:i for i,k in enumerate(keys)}
    feature=load_npz(R36/'features/internal.npz');reps=[];keyids=[];off=[0]
    for i in ix:
        lo,hi=feature['offsets'][i:i+2];reps.append(feature['rep_ids'][lo:hi]);keyids.append(feature['keys'][lo:hi]);off.append(off[-1]+hi-lo)
    np.savez_compressed(HERE/'inputs/internal_candidates.npz',rep_ids=np.concatenate(reps),keys=np.concatenate(keyids),offsets=np.array(off),truth=np.array([lookup[k] for k in meta.iloc[internal[ix]].key]))
    np.save(HERE/'inputs/development_truth.npy',np.array([lookup[k] for k in meta.iloc[dev].key]))
    meta.iloc[dev][['key','scaffold_group','rare']].to_parquet(HERE/'inputs/development_roster.parquet',index=False)
    meta.iloc[internal[ix]][['key','scaffold_group','rare']].to_parquet(HERE/'inputs/internal_roster.parquet',index=False)
    report=dict(status='PREPARED_R39',utc=utc(),fit_identities=len(chosen),internal_identities=len(ix),development_identities=len(dev),
        fit_scaffolds=int(meta.iloc[chosen].scaffold_group.nunique()),fit_rare=int(meta.iloc[chosen].rare.sum()),
        steps_by_epoch=counts,total_steps=sum(counts),modes_by_epoch=mask_counts,
        source_checkpoint_sha256=sha(R34/'models/pretrained_best_internal.pt'),R38_review_sha256=sha(R38/'COMPLETED_REVIEW.json'),
        fit_subset=True,same_real_views_negatives_and_updates=True,no_confirmation_access=True,free_disk_gib=disk())
    save(HERE/'prepared.json',report);state('PREPARED_PENDING_SMOKE',active_process=False,pid=None);log('PREPARED',**report)

if __name__=='__main__':main()
