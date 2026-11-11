import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from commonc import *

def main():
    assert not (C/'PREPARED.json').exists()
    c.disk()
    cfg = c.read(A/'config.json')
    cfg.update(seeds=list(SEEDS), arms=list(ARMS), new_arms=list(NEW_ARMS),
               reused_arm='query_65065', max_runtime_seconds=5400,
               all_peaks=True, capture_local_tokens=False,
               primary='outer4096/mean_query_minus_mean_prior',
               seed_scope='head initialization only; fixed batches and candidates',
               preflight_replay_steps=3)
    c.save(C/'config.json', cfg)
    assert c.sha(B/'fit_centroid.npy') == c.read(B/'CENTROID_FREEZE.json')['file_sha256']
    pins = dict(c.read(B/'INPUT_FREEZE.json')['files'])
    for folder, manifest in [(A, 'TRAINING_COMPLETE.json'), (A,'SCORE_FREEZE.json'), (B,'SCORE_FREEZE.json')]:
        for name, digest in c.read(folder/manifest)['files'].items():
            pins[str((folder/name).relative_to(c.ROOT))] = digest
    paths = list(C.glob('*.py')) + [C/'config.json', C/'PROTOCOL.txt',
        A/'training.jsonl', B/'CENTROID_FREEZE.json', B/'per_query.csv', B/'RESULTS.json',
        A/'REVIEW_AUDIT.json', B/'REVIEW_AUDIT.json',
        c.R34/'inputs/development_pairs.npy', c.R34/'inputs/development_ids.npy',
        c.R63/'transfer/predictions/mass_outer.npy', c.R35/'inputs/development_observed.npz']
    pins.update({str(p.relative_to(c.ROOT)):c.sha(p) for p in paths})
    for name, digest in pins.items():
        assert c.sha(c.ROOT/name) == digest, name
    c.save(C/'PREPARED.json', dict(utc=c.utc(), files=pins, new_training_heads=5,
           reused_training_heads=1, reserved_read=False, query_labels_read=False))
    state('PREPARED', active_process=False)
    update_cycle('PREPARING', eta_minutes=[15,30], preparation_eta_minutes=[20,40])
    print('Prepared R65-C:', len(pins), 'pins; 5 new heads, 1 reused.')

def freeze():
    assert not(C/'RUN_FREEZE.json').exists() and not(C/'STARTED.json').exists()
    verify()
    preflight=c.read(C/'PREFLIGHT.json')
    assert preflight['status']=='PASS_DISCARDED_TECHNICAL_UPDATES'
    assert preflight['prepared_sha256']==c.sha(C/'PREPARED.json')
    pins=dict(c.read(C/'PREPARED.json')['files'])
    for name in ('PREPARED.json','PREFLIGHT.json'):
        pins[str((C/name).relative_to(c.ROOT))]=c.sha(C/name)
    c.save(C/'RUN_FREEZE.json',dict(utc=c.utc(),files=pins,protocol='PROTOCOL.txt',seeds=list(SEEDS),
           five_new_heads=True,reuse_query65065=True,observed_development=True))
    print('Frozen R65-C:',len(pins),'pins.')

if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='freeze':freeze()
    else:main()

