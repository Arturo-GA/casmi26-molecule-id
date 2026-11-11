"""Freeze prepared sources and reused observations before a single training run."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;R63=HERE.parent/'r63_matched_rivals_pilot'
sys.path.insert(0,str(R63))
import common as c
def main():
    assert not(HERE/'STARTED.json').exists() and not(HERE/'RUN_FREEZE.json').exists()
    prep=c.read(HERE/'PREPARED.json');check=c.read(HERE/'PREFLIGHT.json');assert check['status']=='PASS_DISCARDED_TECHNICAL_UPDATES'
    for n,h in check['files'].items():assert c.sha(HERE/n)==h,n
    pins=dict(prep['source_pins'])
    pins.update(c.read(R63/'transfer/INPUT_FREEZE.json')['sources'])
    for n,h in pins.items():assert c.sha(c.ROOT/n)==h,n
    for n,h in prep['r63_input_pins'].items():pins[str((R63/'inputs'/n).relative_to(c.ROOT))]=h
    for n,h in prep['input_pins'].items():pins[str((HERE/'inputs'/n).relative_to(c.ROOT))]=h
    paths=list(HERE.glob('*.py'))+[HERE/'PROTOCOL.txt',HERE/'config.json',HERE/'PREPARED.json',HERE/'PREFLIGHT.json',
        R63/'transfer/RANKING_FREEZE.json',R63/'transfer/PREDICTION_FREEZE.json',R63/'transfer/outer_scores.npz',R63/'transfer/external_orders.npz',
        HERE.parent/'r63_external_component_audit/scores.npz',HERE.parent/'r63_external_component_audit/SCORE_FREEZE.json']
    for n,h in c.read(R63/'TRAINING_COMPLETE.json')['files'].items():pins[str((R63/n).relative_to(c.ROOT))]=h
    for n,h in c.read(R63/'transfer/PREDICTION_FREEZE.json')['files'].items():pins[str((R63/'transfer'/n).relative_to(c.ROOT))]=h
    pins.update({str(p.relative_to(c.ROOT)):c.sha(p) for p in paths})
    for n,h in pins.items():assert c.sha(c.ROOT/n)==h,n
    c.save(HERE/'RUN_FREEZE.json',dict(status='READY_TO_START_PAIRED_CONTROL',utc=c.utc(),files=pins,endpoint2400=True,no_parameter_search=True,no_submission=True,no_reserved_read=True))
    print('FROZEN',len(pins),'sources;freeGiB',c.disk(),flush=True)
if __name__=='__main__':main()
