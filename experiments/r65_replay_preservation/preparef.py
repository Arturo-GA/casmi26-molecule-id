import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commonf import *
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

assert not(R/'PREPARED.json').exists();c.disk()
assert c.read(E/'REVIEW_AUDIT.json')['status']=='PASS_WEIGHTS_RECEIPTS_METRICS_AND_COUNTERFACTUAL'
original=np.load(c.R63/'inputs/train_pairs.npy');mol=np.load(c.R32/'data/molecule.npy',mmap_mode='r')
identities=np.asarray(mol[original[:,0]],int);assert np.array_equal(mol[original[:,1]],identities)
assert len(np.unique(identities))==len(identities)
meta=pd.read_parquet(c.R32/'data/training_identities.parquet');role=np.load(c.R34/'inputs/identity_role.npy')
assert (role[identities]==0).all()
order=sorted(range(len(original)),key=lambda i:hashlib.sha256(('R65F-replay|'+str(meta.iloc[identities[i]].key)).encode()).hexdigest())
selected=np.array(order[:4608]);ids=identities[selected];queries=original[selected]
candidates=np.load(c.R63/'inputs/mass_candidates.npy')[selected];positive=np.load(c.R63/'inputs/mass_positive.npy')[selected]
assert (role[candidates[candidates>=0]]==0).all() and np.array_equal(candidates[np.arange(len(ids)),positive],ids)
used=np.unique(np.r_[ids,candidates[candidates>=0]]);fit=meta.iloc[used];dev=meta[role>0]
overlap={}
for col in ('key','identity_group','scaffold_group'):
    a=set(fit[col].astype(str));b=set(dev[col].astype(str))
    if col=='scaffold_group':a-={'','None','nan'};b-={'','None','nan'}
    overlap[col]=len(a&b);assert overlap[col]==0,(col,overlap[col])
rows=np.unique(queries);cache_ids=np.searchsorted(rows,queries);assert np.array_equal(rows[cache_ids],queries)
schedule=np.random.default_rng(65070).permutation(len(ids));bounds=np.arange(0,len(ids)+1,4)
assert len(bounds)-1==c.read(E/'config.json')['steps']
arrays=dict(replay_identity=ids,replay_queries=queries,replay_candidates=candidates,replay_positive=positive,
    replay_cache=cache_ids,cache_rows=rows,replay_sequence=schedule,replay_bounds=bounds)
for n,v in arrays.items():np.save(R/(n+'.npy'),v)
cfg=dict(c.read(E/'config.json'));cfg.update(arms=list(ARMS),new_arms=list(NEW_ARMS),replay_queries_per_step=4,
    replay_queries=len(ids),replay_weight=.1,teacher_kl_weight=.1,replay_seed=65070,
    noninferiority_margin_mrr=.002,primary_candidate='replay_kd',control_reused='R65-E pair_unfrozen',
    expected_pair_presentations=4608,expected_pair_spectral_presentations=9216,
    expected_replay_spectral_presentations=9216,max_runtime_seconds=7200)
c.save(R/'config.json',cfg)
detail=meta.iloc[ids][['key','identity_group','scaffold_group','formula','rare','libs']].copy()
detail.insert(0,'identity',ids);detail.insert(1,'source_position',selected);detail.to_parquet(R/'replay_manifest.parquet',index=False)
packed=pd.read_parquet(c.R32/'data/packed_metadata.parquet',columns=['row_id','molecule_index','source','adduct','instrument'])
assert np.array_equal(packed.row_id.to_numpy(),np.load(c.R32/'data/row_id.npy'))
assert np.array_equal(meta.molecule_index.to_numpy()[mol],packed.molecule_index.to_numpy())
info=packed.iloc[rows]
pins=dict(c.read(E/'RUN_FREEZE.json')['files']);pins.update(c.read(E/'REPAIR_FREEZE.json')['files'])
for n,h in c.read(E/'SCORE_FREEZE.json')['files'].items():pins[str((E/n).relative_to(c.ROOT))]=h
paths=list(R.glob('*.npy'))+[R/'config.json',R/'PROTOCOL.txt',R/'replay_manifest.parquet',Path(__file__),R/'commonf.py',
    E/'REVIEW_AUDIT.json',E/'RESULTS.json',E/'TRAINING_COMPLETE.json',E/'training.jsonl',E/'TRADEOFF_DIAGNOSIS.json',c.R32/'data/row_id.npy']
pins.update({str(p.relative_to(c.ROOT)):c.sha(p) for p in paths})
for n,h in pins.items():assert c.sha(c.ROOT/n)==h,n
summary=dict(utc=c.utc(),files=pins,replay_identities=len(ids),replay_identity_groups=int(detail.identity_group.nunique()),
    unique_spectra=len(rows),duplicate_view_queries=int((queries[:,0]==queries[:,1]).sum()),
    overlap_with_E_pair_identities=len(set(ids)&set(np.load(E/'pair_identity.npy').reshape(-1))),
    candidate_identities=len(used),fit_development_overlap=overlap,
    sources={str(k):int(v) for k,v in info.source.value_counts().items()},
    instruments={str(k):int(v) for k,v in info.instrument.value_counts().items()},
    rare_identities=int(detail.rare.sum()),queries_with_no_rivals=int(((candidates>=0).sum(1)==1).sum()),
    no_development_scores_for_selection=True,no_reserve=True,control_reused=True)
c.save(R/'PREPARED.json',summary);state('PREPARED',active_process=False);cycle('PREPARED')
print(c.c.json.dumps({k:v for k,v in summary.items() if k!='files'}),flush=True)
