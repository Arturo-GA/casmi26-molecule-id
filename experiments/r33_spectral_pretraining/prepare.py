"""Freeze complete paired epochs and development metrics before model training."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r33_common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def group_rows(rows,molecule):
    order=np.argsort(molecule[rows],kind='stable');rows=rows[order]
    identities,starts,counts=np.unique(molecule[rows],return_index=True,return_counts=True)
    return rows,identities,starts,counts

def paired_plan(rows,molecule,seed,phase):
    ordered,ids,starts,counts=group_rows(rows,molecule)
    groups=np.random.default_rng(seed+phase).permutation(len(ids))
    positions=(groups*2654435761+seed+phase)%counts[groups]
    first=ordered[starts[groups]+positions];second=ordered[starts[groups]+(positions+1)%counts[groups]]
    return np.stack([first,second],-1)

def boundaries(pairs,lengths,max_ids=16,max_blocks=128):
    values=[0];size=0;blocks=0
    for i,pair in enumerate(pairs):
        needed=int(((lengths[pair]+127)//128).sum())
        if size and (size==max_ids or blocks+needed>max_blocks):values.append(i);size=0;blocks=0
        size+=1;blocks+=needed
    values.append(len(pairs));return np.array(values,np.int64)

def main():
    assert not (HERE/'prepared.json').exists();started=time.monotonic();state('PREPARING',active_process=True,pid=os.getpid());disk()
    base=read(R32/'DAY1_FREEZE.json');assert base['status']=='DAY1_COMPLETE_AUDITED_TECHNICAL'
    for path,digest in base['files'].items():assert sha(R32/path)==digest,path
    for path,digest in base['training_array_pins'].items():assert sha(R32/path)==digest,path
    cfg=read(R32/'config.json');cfg.update(stage='R33_AUTHORIZED_PREPARATION',main_training_started=False,
        authorized_utc='2026-11-03T00:49:57+00:00',device='local RTX5070Ti',data='frozen R32',
        auxiliary_control='acquisition-only MLP, same batches and epochs, separate optimizer',
        validation='all4096development identities, fixed paired views and masks',checkpoint_every_steps=1000)
    save(HERE/'config.json',cfg);(HERE/'inputs').mkdir(exist_ok=True)
    folder=R32/'data';mol=np.load(folder/'molecule.npy',mmap_mode='r');role=np.load(folder/'role.npy',mmap_mode='r')
    offsets=np.load(folder/'offsets.npy',mmap_mode='r');lengths=np.diff(offsets);fit=np.flatnonzero(role==0);dev=np.flatnonzero(role==1)
    pairs=[];batch_sizes=[]
    for epoch in range(8):
        p=paired_plan(fit,mol,32033,2*epoch);assert len(p)==113228
        assert len(np.unique(mol[p[:,0]]))==len(p) and np.array_equal(mol[p[:,0]],mol[p[:,1]])
        assert (role[p]==0).all();b=boundaries(p,lengths);pairs.append(p);batch_sizes.append(len(b)-1)
        np.save(HERE/f'inputs/train_boundaries_{epoch}.npy',b)
    pairs=np.stack(pairs);np.save(HERE/'inputs/train_pairs.npy',pairs)
    dp=paired_plan(dev,mol,32034,0);assert len(dp)==4096 and (role[dp]==1).all()
    db=boundaries(dp,lengths);np.save(HERE/'inputs/development_pairs.npy',dp);np.save(HERE/'inputs/development_boundaries.npy',db)
    ids=pd.read_parquet(folder/'training_identities.parquet');assert len(ids)==int(mol.max())+1
    neighbors=read(folder/'development_close_neighbors.json')
    groups={str(i):dict(rare=bool(r.rare),close=bool(neighbors.get(str(r.molecule_index),[])),scaffold=str(r.scaffold_group),
                        elements=str(r.elements),role=str(r.role)) for i,r in enumerate(ids.itertuples()) if r.role=='development'}
    save(HERE/'inputs/groups.json',groups)
    # A global mass-bin prior has no access to query spectra at evaluation time.
    # One contribution per view, each normalized by its own number of eligible peaks.
    peaks=np.load(folder/'spectra.npy',mmap_mode='r');hist=np.zeros(1500,np.float64);massless=0
    for i,row in enumerate(pairs[0].reshape(-1)):
        mz=peaks[offsets[row]:offsets[row+1],0];valid=mz[mz<1500]
        if len(valid):hist+=np.bincount(valid.astype(int),minlength=1500)/len(valid)
        else:massless+=1
        if (i+1)%50000==0:print('MASS_PRIOR',i+1,flush=True)
    # r33_loss requires mass targets in a batch: detect pathological records upfront.
    massless_rows=[]
    for row in np.r_[fit,dev]:
        if not (peaks[offsets[row]:offsets[row+1],0]<1500).any():massless_rows.append(int(row))
    assert not massless_rows, 'Massless targets require explicit objective amendment before launch'
    prior=(hist+.01)/(hist.sum()+15);np.save(HERE/'inputs/mass_prior.npy',prior)
    unique=int(len(np.unique(pairs)))
    assert unique==606596 and pairs.size==1811648
    result=dict(status='PREPARED',utc=utc(),seconds=time.monotonic()-started,fit_identities=113228,development_identities=4096,
        identity_epochs=8,presentations=int(pairs.size),unique_records=unique,steps_by_epoch=batch_sizes,total_steps=sum(batch_sizes),
        development_batches=len(db)-1,all_records_have_eligible_mass_targets=True,main_training_started=False,
        R32_freeze_sha256=sha(R32/'DAY1_FREEZE.json'),R32_array_pins=base['training_array_pins'],
        files={p.relative_to(HERE).as_posix():sha(p) for p in (HERE/'inputs').iterdir() if p.is_file()},
        code_sha256=sha(Path(__file__)),config_sha256=sha(HERE/'config.json'),free_disk_gib=disk(),
        development_neighbors_sha256=sha(folder/'development_close_neighbors.json'))
    save(HERE/'prepared.json',result);state('PREPARED_PENDING_SMOKE',active_process=False,pid=None)
    print(json.dumps({k:v for k,v in result.items() if k not in ['files','R32_array_pins']},indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        import traceback
        state('PREPARATION_ERROR',active_process=False,pid=None,error=repr(exc),traceback=traceback.format_exc());raise
