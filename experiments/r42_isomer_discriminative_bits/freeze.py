import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r42_common import *
assert read(HERE/'checks/smoke.json')['status']=='PASS_TECHNICAL'
assert read(HERE/'checks/initial_evaluation/RESULTS.json')['status']=='PASS_INITIAL_REPLAY'
assert not (HERE/'RUN_FREEZE.json').exists()
paths=list(HERE.glob('*.py'))+[HERE/'PROTOCOL.txt',HERE/'prepared.json',HERE/'config.json',HERE/'launch.ps1']+list((HERE/'inputs').glob('*'))
paths += [R32/'data'/n for n in ('spectra.npy','offsets.npy','conditions.npy','adduct.npy','instrument.npy','molecule.npy',
 'fingerprints_train.npy','properties_train.npy','training_identities.parquet')]
paths += [R32/'foundation_model.py',R32/'training_io.py',R34/'runtime.py',R34/'r34_common.py',R34/'config.json',R34/'models/pretrained_best_internal.pt',
 R34/'inputs/target_statistics.json',R34/'inputs/identity_role.npy',R34/'inputs/development_ids.npy',R34/'inputs/development_pairs.npy',R34/'inputs/development_boundaries.npy',
 R35/'catalogue/fingerprints.npy',R35/'ranking/identity_keys.json',R36/'features/development.npz',R37/'inputs/spectra.npz',R37/'inputs/candidate_pools.json',R37/'inputs/fingerprints.npy',
 R37/'predictions/candidate_scores.npz',R37/'evaluation/per_query.npz',R37/'core.py',R37/'common.py',R41/'formula_cache.json',R41/'COMPLETED_REVIEW.json',
 ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/labels.json',ROOT/'experiments/r38_metadata_robustness/evaluation/per_query.npz']
assert all(p.is_file() for p in paths)
files={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
result=dict(utc=utc(),files=files,technical_check_sha256=sha(HERE/'checks/smoke.json'),initial_replay_sha256=sha(HERE/'checks/initial_evaluation/RESULTS.json'),
    protocol_sha256=sha(HERE/'PROTOCOL.txt'),sealed_reserves_read=False,free_disk_gib=disk())
save(HERE/'RUN_FREEZE.json',result);state('READY_TO_RUN',active_process=False,pid=None);log('FROZEN',pins=len(files))
