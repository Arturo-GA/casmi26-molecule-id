import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import ast

def main():
    assert not (HERE/'RUN_FREEZE.json').exists(),'Existing freeze must be preserved'
    assert read(HERE/'checks/preflight.json')['status']=='PASS' and read(HERE/'checks/pipeline.json')['status']=='PASS'
    code=['common.py','core.py','prepare.py','experiment.py','preflight.py','check_pipeline.py','freeze.py','run.py','launch.ps1','PROTOCOL.txt']
    for name in code:
        if name.endswith('.py'):ast.parse((HERE/name).read_text(encoding='utf8'),filename=name)
    paths=[HERE/name for name in code]+[HERE/'checks/preflight.json',HERE/'checks/pipeline.json',HERE/'inputs/internal_roster.parquet',HERE/'inputs/split_manifest.json',
        R34/'inputs/target_statistics.json',R34/'inputs/fit_ids.npy',R32/'target_contract.json',R32/'data/training_identities.parquet',R32/'data/instrument.npy',
        R32/'data/properties_train.npy',R32/'data/development_close_neighbors.json',R35/'COMPLETED_REVIEW.json',R35/'catalogue/manifest.json',
        R35/'catalogue/representations.parquet',R35/'catalogue/fingerprints.npy',R35/'ranking/identity_keys.json']
    for panel in ('internal','development'):
        paths += [R34/f'inputs/{panel}_ids.npy',R34/f'inputs/{panel}_pairs.npy',R35/f'inputs/{panel}_observed.npz',
                  R35/f'ranking/{panel}_union_20_pretrained.npz',R35/f'results/{panel}_union_20_pretrained_per_query.npz']
        for model in ('pretrained','acquisition','scratch'):paths += [prediction_path(panel,model),prediction_manifest(panel,model)]
        paths.append(prediction_path(panel,'pretrained','logits'))
    pins={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(paths),key=str)}
    save(HERE/'RUN_FREEZE.json',dict(utc=utc(),files=pins,grid=LAMBDAS,arms=ARMS,seed=SEED,
        cpu_threads=1,gpu_required=False,network_required=False,confirmation_access=False,
        min_fit_positives=100,selection_min_gain=.002,recall25_max_drop=.005,rare_mrr_max_drop=.02,rare_guard_min_queries=20))
    state('READY_TO_START',active_process=False,freeze_sha256=sha(HERE/'RUN_FREEZE.json'));log('R36_FROZEN',files=len(pins))

if __name__=='__main__':main()
