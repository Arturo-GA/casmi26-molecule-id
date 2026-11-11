"""Freeze technical checks and every executable dependency before scientific training."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common65 import *
def main():
    assert not(HERE/'RUN_FREEZE.json').exists() and not(HERE/'STARTED.json').exists()
    check=read(HERE/'PREFLIGHT.json');assert check['status']=='PASS_DISCARDED_TECHNICAL_UPDATES'
    pins=dict(read(HERE/'PREPARED.json')['source_pins']);pins.update(check['source_pins'])
    assert read(HERE/'SCORING_SMOKE.json')['status']=='PASS_QUERY_ONLY_FULL_SCORING_PATH'
    for p in list(HERE.glob('*.py'))+[HERE/'PROTOCOL.txt',HERE/'config.json',HERE/'PREPARED.json',HERE/'PREFLIGHT.json',HERE/'SCORING_SMOKE.json',
              HERE.parent/'r63_external_component_audit/scores.npz',HERE.parent/'r63_continuation_control/REVIEW_AUDIT.json']:
        pins[str(p.relative_to(ROOT))]=sha(p)
    for n,h in pins.items():assert sha(ROOT/n)==h,n
    save(HERE/'RUN_FREEZE.json',dict(status='READY_TO_START_R65A',utc=utc(),files=pins,endpoint=2400,no_selection=True,no_reserved_read=True,no_submission=True))
    print('RUN_FROZEN',len(pins),'sources;freeGiB',disk(),flush=True)
if __name__=='__main__':main()
