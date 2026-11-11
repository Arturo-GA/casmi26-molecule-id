"""Independent memberships and brute-force window review; no new fitting."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/r49_tims_public_reliability'))
from r49_common import read,save,sha,utc,loadz,disk
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
R10=ROOT/'experiments/r10_r8_confirmation_0479_gpu';R35=ROOT/'experiments/r35_open_retrieval';R37=ROOT/'experiments/r37_strong_base_transfer'
pins=read(HERE/'INPUT_FREEZE.json')['files']
for p,h in pins.items():assert sha(ROOT/p)==h,p
for p,h in read(HERE/'RETRIEVAL_FREEZE.json')['files'].items():assert sha(HERE/p)==h,p
f=pd.read_parquet(HERE/'per_query.parquet');r=read(HERE/'RESULTS.json');pools=read(R37/'inputs/candidate_pools.json')
cat=pd.read_parquet(R35/'catalogue/representations.parquet');mass=cat.mass.to_numpy(dtype=float)
spectra=loadz(R37/'inputs/spectra.npz');windows={p:loadz(HERE/f'retrieval/windows_{p}.npz') for p in (10,20,30)}
labels={x['molecule_id']:x for x in read(R10/'upload/labels.json')}
assert len(f)==len(pools)==512
cat_keys=set(cat.key)
for q,row in enumerate(f.itertuples()):
    pool=pools[q];assert row.molecule_id==pool['molecule_id'];assert row.key==labels[row.molecule_id]['key']
    keys=[i['key'] for i in pool['identities']]
    assert row.baseline_rank==(keys[:25].index(row.key)+1 if row.key in keys[:25] else 0)
    assert row.expanded_pool_rank==(keys.index(row.key)+1 if row.key in keys else 0)
    assert row.in_catalogue==(row.key in cat_keys)
    for ppm,z in windows.items():
        a,b=map(int,z['offsets'][q:q+2]);ids=z['indices'][a:b]
        assert len(ids)==len(np.unique(ids))
        assert getattr(row,f'window_{ppm}_hit')==(row.key in set(cat.key.iloc[ids]))
# Brute-force all catalogue masses for a fixed evenly spaced audit sample.
checked=0
for q in np.linspace(0,511,24,dtype=int):
    take=np.flatnonzero(spectra['query']==q)
    err=np.min(np.abs(mass[:,None]-spectra['neutral'][take][None,:])/spectra['precursor'][take][None,:]*1e6,axis=1)
    for ppm,z in windows.items():
        a,b=map(int,z['offsets'][q:q+2]);assert np.array_equal(z['indices'][a:b],np.flatnonzero(err<=ppm));checked+=1
assert sum(r['all']['categories'].values())==512
assert r['all']['top25']==int((f.baseline_rank>0).sum())
assert r['all']['expanded_pool']==int((f.expanded_pool_rank>0).sum())
assert r['historical_splits']['confirmation']['queries']==384
assert r['historical_splits']['confirmation']['top1']==132
assert r['historical_splits']['confirmation']['top25']==251
save(HERE/'COMPLETED_REVIEW.json',dict(status='PASS',utc=utc(),input_pins=len(pins),query_memberships=512,brute_force_windows=checked,
    results_sha256=sha(HERE/'RESULTS.json'),per_query_sha256=sha(HERE/'per_query.parquet'),free_disk_gib=disk(),sealed_reserves_opened=False))
s=read(HERE/'state.json');s.update(stage='COMPLETE_AUDITED_DIAGNOSTIC',active_process=False,updated_utc=utc());save(HERE/'state.json',s)
print('R53 audit PASS: 512 memberships, 72 brute-force windows, historical 384 replay.')
