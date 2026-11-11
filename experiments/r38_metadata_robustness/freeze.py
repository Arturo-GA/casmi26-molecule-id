import sys,ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r38_common import *
assert not (HERE/'RUN_FREEZE.json').exists()
assert read(HERE/'checks/smoke.json')['status']=='PASS_R38_SMOKE'
paths=list(HERE.glob('*.py'))+[HERE/'PROTOCOL.txt',HERE/'launch.ps1',HERE/'prepared.json',HERE/'checks/smoke.json']+list((HERE/'inputs').iterdir())
paths += [R37/'infer.py',R37/'common.py',R32/'foundation_model.py',R34/'config.json',R34/'inputs/target_statistics.json',R34/'checks/completed_checkpoint_replay.json',
          R35/'catalogue/fingerprints.npy',R35/'ranking/identity_keys.json',R36/'features/development.npz',R36/'features/development.json']
paths += [R32/f'data/{n}.npy' for n in ('spectra','offsets','conditions','adduct','instrument','fingerprints_train')]
paths += [R34/f'inputs/{n}' for n in ('development_ids.npy','development_pairs.npy','development_boundaries.npy','development_pools.json','fit_ids.npy','internal_ids.npy')]
for arm in ARMS:
    paths += [R34/f'models/{arm}_best_internal.pt',logits_path(arm,'original'),
              R34/f'evaluation/development/best_internal_{arm}_per_identity.npz',R35/f'results/development_union_20_{arm}_per_query.npz']
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf8'))
save(HERE/'RUN_FREEZE.json',dict(utc=utc(),files={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(paths))},
    arms=ARMS,modes=MODES,n=4096,decision_min_mrr_drop=.02,bootstrap_seed=38038,bootstrap_samples=5000,
    CPU_threads=1,GPU_GiB=6,parameters_fit=0,next_experiment='R39 after audit, authorized without further confirmation'))
state('READY_TO_RUN',active_process=False,freeze_sha256=sha(HERE/'RUN_FREEZE.json'));log('FROZEN')
