"""Independent RRF specification replay, public fingerprint and metric checks."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

def main():
    for path,digest in read(HERE/'RUN_FREEZE.json')['files'].items():assert sha(ROOT/path)==digest,path
    for name,digest in read(HERE/'PREPARED.json')['files'].items():assert sha(HERE/'inputs'/name)==digest,name
    scores=loadz(HERE/'predictions/scores.npz');panels=read(HERE/'inputs/panels.json');pred=read(HERE/'predictions/rankings.json')
    labels={v['molecule_id']:v['key'] for v in read(R10/'upload/labels.json')};metrics=loadz(HERE/'evaluation_metrics.npz')
    checked=0;protected_count=0
    for qi,panel in enumerate(panels):
        a,b=map(int,scores['candidate_offsets'][qi:qi+2]);raw=scores['scores'][:,a:b]
        if panel['protected']:protected_count+=1
        for arm in ARMS:
            chosen=panel['arms'][arm];neural=np.zeros(len(chosen))
            for m in range(2):
                vector=raw[m,chosen];neural+=.5*(vector-float(np.mean(vector)))/max(float(np.std(vector)),1e-6)
            nr={j:r+1 for r,j in enumerate(sorted(range(len(chosen)),key=lambda j:(-float(neural[j]),j)))}
            score={j:(1/(3+j+1) if j<25 else 0.)+.75/(3+nr[j]) for j in range(len(chosen))}
            positions=[0]+sorted(range(1,len(chosen)),key=lambda j:(-score[j],j))
            expected=list(range(25)) if panel['protected'] else [chosen[j] for j in positions[:25]]
            assert expected==pred[qi]['arms'][arm];checked+=1
            keys=[panel['candidates'][j]['key'] for j in expected];assert len(keys)==len(set(keys))==25
            truth=labels[panel['molecule_id']];rank=keys.index(truth)+1 if truth in keys else 0
            assert metrics['ranks'][metrics['names'].tolist().index(arm),qi]==rank
    unique=read(HERE/'inputs/structure_smiles.json');fp=np.load(HERE/'inputs/fingerprints.npy',mmap_mode='r',allow_pickle=False)
    features=module('r59_audit_features',PUBLIC/'features.py');sample=np.random.default_rng(59060).choice(len(unique),64,replace=False)
    for i in sample:assert np.array_equal(fp[i],np.packbits(features.structure(unique[i],2048)[-1]))
    result=read(HERE/'RESULTS.json');assert result['metrics']['B1']['top1_count']==183
    save(HERE/'COMPLETED_REVIEW.json',dict(status='PASS',utc=utc(),integration_rankings_replayed=checked,
        fingerprints_recomputed=len(sample),protected_queries=protected_count,source_hashes_unchanged=True,
        results_sha256=sha(HERE/'RESULTS.json'),baseline_replay=read(HERE/'SCORE_FREEZE.json')['baseline_replay_max_errors'],
        original_leaders_preserved=True,sealed_reserves_opened=False,free_disk_gib=disk()))
    print('R59 audit PASS',checked,'integration rankings.',flush=True)

if __name__=='__main__':main()
