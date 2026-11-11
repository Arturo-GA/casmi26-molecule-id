"""Freeze protocol, implementation, all source inputs and fixed predictions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r35_common import *
import ast

def main():
    assert not (HERE/'RUN_FREEZE.json').exists(),'Existing freeze: do not silently replace'
    assert read(HERE/'checks/preflight.json')['status']=='TECHNICAL_PASS'
    assert read(HERE/'checks/pipeline_fixture.json')['status']=='PASS'
    scripts=['r35_common.py','catalogue.py','retrieval.py','analyze.py','audit_ranking.py','preflight.py','check_pipeline.py','freeze.py','run.py','PROTOCOL.txt','launch.ps1']
    for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf8'),filename=str(p))
    paths=[HERE/name for name in scripts]+[ROOT/'data/train.parquet',TRAIN_KEYS,COCONUT,ROOT/'data/external/coconut/COCONUT_ATTRIBUTION.md',
        ROOT/'tools/metric_key.py',R32/'target_contract.json',R32/'data/packed_metadata.parquet',R32/'data/conditions.npy',R32/'data/molecule.npy',
        R32/'data/training_identities.parquet',R32/'data/development_close_neighbors.json',R34/'inputs/target_statistics.json',
        R34/'COMPLETED_REVIEW.json',PROBE/'inputs/development_permutation.npy',PROBE/'metrics.py',HERE/'checks/preflight.json']
    for panel in ('internal','development'):
        paths += [R34/f'inputs/{panel}_{kind}.npy' for kind in ['ids','pairs']]
        paths += [prediction_path(panel,a) for a in ARMS[:3]]
        paths += [prediction_manifest(panel,a) for a in ARMS[:3]]
        paths += [HERE/f'inputs/{panel}_observed.npz']
    unique=sorted(set(paths),key=str)
    files={p.relative_to(ROOT).as_posix():sha(p) for p in unique}
    save(HERE/'RUN_FREEZE.json',dict(utc=utc(),files=files,arms=ARMS,catalogs=CATALOGS,ppms=PPMS,seed=SEED,
        labels_joined_only_after_rankings_frozen=True,confirmation_access=False,network_required=False,
        cpu_threads=1,new_gpu_training=False,automatic_retry=False))
    state('READY_TO_START',active_process=False,freeze_sha256=sha(HERE/'RUN_FREEZE.json'));log('FROZEN',files=len(files))

if __name__=='__main__':main()
