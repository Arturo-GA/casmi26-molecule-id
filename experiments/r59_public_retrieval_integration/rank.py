"""Freeze all integration arms before evaluation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

def main():
    assert not (HERE/'PREDICTION_FREEZE.json').exists()
    assert sha(HERE/'predictions/scores.npz')==read(HERE/'SCORE_FREEZE.json')['score_file_sha256']
    scores=loadz(HERE/'predictions/scores.npz');panels=read(HERE/'inputs/panels.json');predictions=[]
    for qi,panel in enumerate(panels):
        assert panel['molecule_id']==str(scores['query_ids'][qi])
        a,b=map(int,scores['candidate_offsets'][qi:qi+2]);raw=scores['scores'][:,a:b]
        output={}
        for arm in ARMS:
            chosen=np.asarray(panel['arms'][arm],dtype=int)
            order=fused_order(raw[:,chosen],25,panel['protected'])
            output[arm]=chosen[order].tolist()
            assert output[arm][0]==0 and len(output[arm])==len(set(output[arm]))==25
        predictions.append(dict(molecule_id=panel['molecule_id'],arms=output))
    save(HERE/'predictions/rankings.json',predictions)
    save(HERE/'PREDICTION_FREEZE.json',dict(status='INTEGRATION_RANKINGS_FROZEN',utc=utc(),queries=512,arms=list(ARMS),
        primary='B1',rankings_sha256=sha(HERE/'predictions/rankings.json'),scores_sha256=sha(HERE/'predictions/scores.npz'),
        labels_read=False,original_leaders_preserved=True,sealed_reserves_opened=False))
    print('All four integration arms frozen before answer join.',flush=True)

if __name__=='__main__':main()
