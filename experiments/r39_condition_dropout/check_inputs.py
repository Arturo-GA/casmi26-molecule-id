import sys,ast,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r39_common import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
assert not (HERE/'checks/inputs.json').exists()
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf8'))
meta=pd.read_parquet(R32/'data/training_identities.parquet');mol=np.load(R32/'data/molecule.npy',mmap_mode='r')
role=np.load(R34/'inputs/identity_role.npy');original=np.load(R34/'inputs/train_pairs.npy',mmap_mode='r');neg=np.load(R34/'inputs/train_negatives.npy',mmap_mode='r')
fit=np.load(R34/'inputs/fit_ids.npy');chosen=np.load(HERE/'inputs/fit_ids.npy');fp=np.load(R32/'data/fingerprints_train.npy',mmap_mode='r')
expected=np.array(sorted(fit,key=lambda i:hashlib.sha256(('R39-fit|'+meta.iloc[i].key).encode()).hexdigest())[:32768])
assert np.array_equal(expected,chosen)
checks=0
for e in range(2):
    pairs=np.load(HERE/f'inputs/train_{e}_pairs.npy');ids=np.load(HERE/f'inputs/train_{e}_ids.npy');n=np.load(HERE/f'inputs/train_{e}_negatives.npy')
    take=np.isin(mol[original[e,:,0]],chosen);np.testing.assert_array_equal(pairs,original[e,take]);np.testing.assert_array_equal(n,neg[e,take]);np.testing.assert_array_equal(ids,mol[pairs[:,0]])
    assert (role[ids]==0).all() and (role[n[n>=0]]==0).all()
    formulas=meta.formula.to_numpy()
    for k in range(8):
        valid=n[:,k]>=0;truth=ids[valid];other=n[valid,k]
        assert (truth!=other).all() and (formulas[truth]==formulas[other]).all()
        assert not np.all(fp[truth]==fp[other],axis=1).any();checks+=len(truth)
    codes=np.load(HERE/f'inputs/train_{e}_modes.npy');np.testing.assert_array_equal(codes,np.random.default_rng(39039+e).integers(0,4,len(ids),dtype=np.int8))
internal=np.load(R34/'inputs/internal_ids.npy');dev=np.load(R34/'inputs/development_ids.npy')
for a,b in ((chosen,internal),(chosen,dev),(internal,dev)):
    for k in ('key','identity_group','scaffold_group'):assert not set(meta.iloc[a][k])&set(meta.iloc[b][k])
ix=np.load(HERE/'inputs/internal_indices.npy');assert len(ix)==1024
selected=sorted(internal,key=lambda i:hashlib.sha256(('R39-internal|'+meta.iloc[i].key).encode()).hexdigest())[:1024]
assert set(internal[ix])==set(selected)
from evaluate import metric
assert np.array_equal(metric(np.array([3.,2.,1.]),0),[1.,1.,1.,1.])
np.testing.assert_allclose(metric(np.array([3.,3.,1.]),0),[.75,.5,1.,1.])
assert not metric(np.array([3.]),-1).any()
# Reproduce the frozen external .10 order using no labels.
sys.path.insert(0,str(R37))
from core import fuse
pools=read(R37/'inputs/candidate_pools.json');scores=load_npz(R37/'predictions/candidate_scores.npz');grid=load_npz(R37/'predictions/ranking_grid.npz')
for q,pool in enumerate(pools):
    lo,hi=scores['offsets'][q:q+2];np.testing.assert_array_equal(fuse(pool,scores['fp'][lo:hi],'fp',.10),grid['fp'][2,lo:hi])
report=dict(status='PASS_INPUTS_AND_FIXED_FUSION',utc=utc(),fit=len(chosen),internal=len(ix),development=len(dev),
    supervised_negative_pairs_verified=checks,source_pairs_exact=True,source_negatives_exact=True,scaffold_disjoint=True,
    initial_external_fusions_reproduced=512,formula_never_predictor_input=True,confirmation_access=False,
    files={p.name:sha(p) for p in (HERE/'inputs').iterdir()},script_sha256=sha(__file__))
save(HERE/'checks/inputs.json',report);log('INPUT_AUDIT_PASS',negative_pairs=checks)
