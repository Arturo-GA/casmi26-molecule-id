import sys,ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
assert not (HERE/'RUN_FREEZE.json').exists()
assert read(HERE/'checks/preflight.json')['status']=='PASS_PREFLIGHT'
assert read(HERE/'checks/exposure.json')['training_identity_overlap']==0
assert read(HERE/'checks/smoke.json')['status']=='PASS_SMOKE_WITHOUT_LABELS'
paths=list(HERE.glob('*.py'))+[HERE/'PROTOCOL.txt',HERE/'launch.ps1',HERE/'prepared.json']
paths+=list((HERE/'inputs').glob('*'))+list((HERE/'checks').glob('*.json'))
paths+=[R10/'upload/queries.parquet',R10/'upload/labels.json',R10/'upload/calibration_labels.json',R10/'upload/confirmation_labels.json',
        R10/'upload/launch_manifest.json',R10/'upload/panel_manifest.json',R10/'output/r10_baseline_0479.csv',
        R10/'output/r10_candidate_context.json',R10/'post_run_candidate_keys.json',R10/'output/neural_candidate_features.parquet',
        R10/'output/r10_baseline_integrity.json',R10/'output/r10_complete.json',R10/'post_run_audit.json',
        R34/'config.json',R34/'inputs/target_statistics.json',R34/'checks/completed_checkpoint_replay.json',
        R32/'foundation_model.py',R32/'target_contract.json',R32/'data/training_identities.parquet',
        R36/'ADOPTED_COMPONENT.json',ROOT/'tools/metric_key.py']
paths += [R34/f'models/{arm}_best_internal.pt' for arm in ('pretrained','scratch','acquisition')]
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf8'))
pins={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(paths)) if p.is_file()}
result=dict(utc=utc(),files=pins,alpha_grid=ALPHAS,arms=ARMS,cpu_threads=1,gpu_cap_gib=6,
    models_frozen=True,query_labels_predictor_input=False,reserves_access=False,auto_retry=False,
    base='complete cached 0.479',evaluation='observed R10 external 384, not fresh confirmation',
    compute_estimate_minutes=[5,15],review_estimate_minutes=[20,40])
save(HERE/'RUN_FREEZE.json',result);state('READY_TO_RUN',active_process=False,freeze_sha256=sha(HERE/'RUN_FREEZE.json'))
log('FROZEN',source_pins=len(pins))
