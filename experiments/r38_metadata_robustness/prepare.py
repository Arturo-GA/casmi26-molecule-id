import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r38_common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def describe(meta,molecules):
    return dict(spectra=len(meta),identities=int(len(np.unique(molecules))),
        instrument={str(k):int(v) for k,v in meta.instrument.value_counts().items()},
        energy_known={str(k):int(v) for k,v in meta.ce_known.value_counts().items()},
        joint=[dict(instrument=int(i),known=bool(k),spectra=int(len(g))) for (i,k),g in meta.groupby(['instrument','ce_known'])],
        sources={str(k):int(v) for k,v in meta.source.value_counts().items()})

start=time.monotonic();assert not (HERE/'prepared.json').exists();disk()
for name in ('inputs','checks','predictions','evaluation','cache'):(HERE/name).mkdir(exist_ok=True)
state('PREPARING',active_process=True,pid=os.getpid())
meta=pd.read_parquet(R32/'data/packed_metadata.parquet',columns=['instrument','adduct','ce_known','source'])
molecules=np.load(R32/'data/molecule.npy',mmap_mode='r');roles=np.load(R34/'inputs/identity_role.npy')
fit_rows=np.flatnonzero(roles[molecules]==0);pairs=np.load(R34/'inputs/development_pairs.npy');ids=np.load(R34/'inputs/development_ids.npy')
training=np.load(R34/'inputs/train_pairs.npy',mmap_mode='r');actual_rows=np.asarray(training).reshape(-1)
assert (roles[molecules[actual_rows]]==0).all();assert np.array_equal(molecules[pairs[:,0]],ids)
identities=pd.read_parquet(R32/'data/training_identities.parquet')
fit_ids=np.load(R34/'inputs/fit_ids.npy');inner=np.load(R34/'inputs/internal_ids.npy')
for a,b in ((fit_ids,inner),(fit_ids,ids),(inner,ids)):
    assert not set(identities.iloc[a].scaffold_group)&set(identities.iloc[b].scaffold_group)
inventory=dict(utc=utc(),available_fit=describe(meta.iloc[fit_rows],molecules[fit_rows]),
    R34_presented=describe(meta.iloc[actual_rows],molecules[actual_rows]),
    development_views=describe(meta.iloc[pairs.reshape(-1)],molecules[pairs.reshape(-1)]),
    fit_identities=len(fit_ids),fit_rare=int(identities.iloc[fit_ids].rare.sum()),
    fit_positive_elements=dict(zip(read(R32/'target_contract.json')['property_names'][:12],read(R34/'inputs/target_statistics.json')['property_positive_count'][:12])))
save(HERE/'inputs/inventory.json',inventory)
identities.iloc[ids][['key','scaffold_group','rare']].reset_index(drop=True).to_parquet(HERE/'inputs/roster.parquet',index=False)
conditions=np.load(R32/'data/conditions.npy',mmap_mode='r')
np.save(HERE/'inputs/ce_known.npy',(np.asarray(conditions[pairs])[:,:,3]>0).any(1))
instrument=np.load(R32/'data/instrument.npy',mmap_mode='r');np.save(HERE/'inputs/instrument_known.npy',(np.asarray(instrument[pairs])>0).any(1))
keys=read(R36/'RUN_FREEZE.json')['files']
for p in [R36/'features/development.npz',R35/'catalogue/fingerprints.npy']:
    expected=read(R36/'features/development.json')['sha256'] if p.name=='development.npz' else keys[p.relative_to(ROOT).as_posix()]
    assert sha(p)==expected
result=dict(status='PREPARED',utc=utc(),seconds=time.monotonic()-start,queries=4096,views=8192,
    all_existing_development_used=True,new_holdout=False,fit_identity_count=len(fit_ids),
    original_CE_known_queries=int(np.load(HERE/'inputs/ce_known.npy').sum()),
    original_instrument_known_queries=int(np.load(HERE/'inputs/instrument_known.npy').sum()),
    files={p.name:sha(p) for p in (HERE/'inputs').iterdir()},free_disk_gib=disk())
save(HERE/'prepared.json',result);state('PREPARED',active_process=False);log('PREPARED',**result)
