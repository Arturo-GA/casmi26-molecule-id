import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commone import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not(E/'PREPARED.json').exists();c.disk();census=c.read(E/'CENSUS.json')
    for n,h in census['source_pins'].items():assert c.sha(c.ROOT/n)==h,n
    for n,h in census['files'].items():assert c.sha(E/n)==h,n
    eligible=pd.read_parquet(E/'eligible_fit_pairs.parquet').sort_values('hash_order')
    hard=eligible[eligible.hard].groupby('formula',sort=False).head(4).head(768)
    assert len(hard)>=256 and hard.formula.nunique()>=100
    other=eligible[~eligible.hard].groupby('formula',sort=False).head(4).head(len(hard));assert len(other)==len(hard)
    selected=pd.concat([hard,other]).sort_values('hash_order').reset_index(drop=True);selected['pair_index']=np.arange(len(selected))
    selected.to_parquet(E/'selected_fit_pairs.parquet',index=False)
    mols=np.load(c.R32/'data/molecule.npy',mmap_mode='r');original=np.load(c.R63/'inputs/train_pairs.npy')
    where={int(v):i for i,v in enumerate(mols[original[:,0]])};mass=np.load(c.R63/'inputs/mass_candidates.npy');pos=np.load(c.R63/'inputs/mass_positive.npy')
    identity=selected[['identity_a','identity_b']].to_numpy(np.int64);spectra=selected[['row_a','row_b']].to_numpy(np.int64)
    assert np.array_equal(mols[spectra],identity)
    ix=np.array([[where[int(i)] for i in pair] for pair in identity]);ordinary=mass[ix];positive=pos[ix]
    assert np.array_equal(np.take_along_axis(ordinary,positive[:,:,None],axis=2)[:,:,0],identity)
    role=np.load(c.R34/'inputs/identity_role.npy');assert (role[ordinary[ordinary>=0]]==0).all() and (role[identity]==0).all()
    rows=np.unique(spectra);cache_ids=np.searchsorted(rows,spectra);assert np.array_equal(rows[cache_ids],spectra)
    schedule=[];bounds=[0]
    for epoch in range(3):
        order=np.random.default_rng(65069+epoch).permutation(len(selected));schedule.extend(order.tolist())
        start=bounds[-1]
        bounds.extend(start+list_stop for list_stop in range(4,len(selected),4));bounds.append(start+len(selected))
    arrays=dict(pair_identity=identity,pair_spectra=spectra,pair_cache=cache_ids,ordinary_candidates=ordinary,
        ordinary_positive=positive,cache_rows=rows,train_sequence=np.array(schedule,np.int64),train_bounds=np.array(bounds,np.int64))
    for name,value in arrays.items():np.save(E/(name+'.npy'),value)
    assert np.diff(arrays['train_bounds']).max()<=4 and len(schedule)==3*len(selected)
    cfg=dict(seed=65069,head_seed=65065,arms=list(ARMS),epochs=3,steps=len(bounds)-1,pairs_per_batch=4,
        head_lr=.0002,encoder_lr=.00002,weight_decay=.01,foreach=False,ranking_weight=.1,temperature=10.,
        distillation_weight=.1,clip_norm=1.,encoder_sha256=c.sha(c.R63/'models/mass_step2400.pt'),
        head_sha256=c.sha(A/'models/global_step2400.pt'),max_runtime_seconds=7200,encoder_eval_mode=True,
        trainable_encoder_prefix='global_.layers.3.',selection='fixed_final_endpoint',max_gpu_gib=6,min_free_disk_gib=20)
    c.save(E/'config.json',cfg)
    pins=dict(c.read(C/'RUN_FREEZE.json')['files']);pins.update(c.read(D/'PREPARED.json')['files']);pins.update(census['source_pins'])
    for folder,manifest in [(D,'SCORE_FREEZE.json')]:
        for n,h in c.read(folder/manifest)['files'].items():pins[str((folder/n).relative_to(c.ROOT))]=h
    paths=list(E.glob('*.py'))+list(E.glob('*.npy'))+[E/'config.json',E/'PROTOCOL.txt',E/'CENSUS.json',E/'selected_fit_pairs.parquet',
         D/'RESULTS.json',D/'REVIEW_AUDIT.json',D/'per_case.csv',C/'outer_scores.npz',C/'external_scores.npz',C/'external_orders.npz',
         C/'RESULTS.json',C/'REVIEW_AUDIT.json',B/'fit_centroid.npy']
    pins.update({str(p.relative_to(c.ROOT)):c.sha(p) for p in paths})
    for n,h in pins.items():assert c.sha(c.ROOT/n)==h,n
    included=(ordinary==identity[:,::-1,None]).any(2)
    report=dict(utc=c.utc(),files=pins,selected_pairs=len(selected),hard_pairs=len(hard),close065_pairs=int((selected.tanimoto>=.65).sum()),
        formulas=int(selected.formula.nunique()),identities=len(np.unique(identity)),unique_spectra=len(rows),
        steps=cfg['steps'],spectral_presentations=2*len(schedule),pair_presentations=len(schedule),
        counterpart_already_in_ordinary_fraction=float(included.mean()),selection_no_scores=True,fit_only=True)
    c.save(E/'PREPARED.json',report);state('PREPARED_FOR_CACHE_AND_PREFLIGHT',active_process=False);cycle('PREPARED_FOR_CACHE_AND_PREFLIGHT')
    print(c.c.json.dumps({k:v for k,v in report.items() if k!='files'}),flush=True)

if __name__=='__main__':main()
