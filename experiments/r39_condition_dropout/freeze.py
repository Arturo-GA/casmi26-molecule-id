import sys,ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r39_common import *
assert not (HERE/'RUN_FREEZE.json').exists()
assert read(HERE/'checks/smoke.json')['status']=='PASS_TECHNICAL_ONLY'
assert read(HERE/'checks/inputs.json')['status']=='PASS_INPUTS_AND_FIXED_FUSION'
assert read(HERE/'checks/smoke.json')['learning_script_sha256']==sha(HERE/'learning.py')
paths=list(HERE.glob('*.py'))+[HERE/n for n in ('PROTOCOL.txt','config.json','prepared.json','launch.ps1','checks/smoke.json','checks/inputs.json')]+list((HERE/'inputs').iterdir())
paths += [R34/n for n in ('runtime.py','r34_common.py','config.json','models/pretrained_best_internal.pt','inputs/target_statistics.json','inputs/identity_role.npy',
    'inputs/fit_ids.npy','inputs/internal_ids.npy','inputs/development_ids.npy','inputs/train_pairs.npy','inputs/train_negatives.npy','inputs/internal_pairs.npy',
    'inputs/development_pairs.npy','inputs/development_boundaries.npy','inputs/development_pools.json')]
paths += [R32/'foundation_model.py',R32/'training_io.py',R32/'data/training_identities.parquet']
paths += [R32/f'data/{n}.npy' for n in ('spectra','offsets','conditions','adduct','instrument','molecule','fingerprints_train','properties_train')]
paths += [R35/'catalogue/fingerprints.npy',R35/'ranking/identity_keys.json',R36/'features/internal.npz',R36/'features/development.npz']
paths += [R38/n for n in ('COMPLETED_REVIEW.json','evaluation/per_query.npz','inputs/ce_known.npy','inputs/instrument_known.npy')]
paths += [R37/n for n in ('core.py','common.py','inputs/spectra.npz','inputs/candidate_pools.json','inputs/fingerprints.npy',
    'predictions/candidate_scores.npz','predictions/ranking_grid.npz','evaluation/per_query.npz')]
paths += [R10/'upload/labels.json'] # Already observed R10 panel, not a sealed R32/R27/R21/R22 reserve.
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf8'))
save(HERE/'RUN_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(paths))},
    protocol_sha256=sha(HERE/'PROTOCOL.txt'),config_sha256=sha(HERE/'config.json'),cpu_threads=1,gpu_cap_gib=6,
    user_authorized_cycle='Complete R30 through R39',submission=False,confirmation_access=False))
state('READY_TO_RUN',active_process=False,pid=None,freeze_sha256=sha(HERE/'RUN_FREEZE.json'));log('FROZEN',files=len(set(paths)))
