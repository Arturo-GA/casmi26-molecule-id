"""Executed only after B screen and audit pass. No outer answer access."""
import sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from learning import *

@torch.inference_mode()
def main():
    assert read(HERE/'B_RESULTS.json')['screen_passed'] and read(HERE/'B_REVIEW.json')['status']=='AUDIT_PASSED';assert not (HERE/'OUTER_PREDICTION_FREEZE.json').exists();settings();a=loadz(R49/'inputs/queries.npz');source=np.load(R47/'predictions/features.npy',mmap_mode='r');N=len(a['query_ids']);features=np.zeros((N,6,346),np.float32);valid=np.zeros((N,6),bool)
    for q in range(N):
        lo,hi=a['view_offsets'][q:q+2];features[q,:hi-lo]=source[a['source_weight_position'][lo:hi]];valid[q,:hi-lo]=True
    selected=read(HERE/'SELECTION_FREEZE.json');weights={};replays={}
    for arm in ARMS:
        seed_weights=[]
        for seed in SEEDS:
            item=selected['arms'][arm][str(seed)];path=ROOT/item['path'];assert sha(path)==item['sha256'];net=Gate(arm).cuda();net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model']);net.eval();parts=[]
            for lo in range(0,N,128):parts.append(net(torch.tensor(features[lo:lo+128],device='cuda'),torch.tensor(valid[lo:lo+128],device='cuda')).cpu().numpy())
            w=np.concatenate(parts);cpu=copy.deepcopy(net).cpu();expected=cpu(torch.tensor(features[:12]),torch.tensor(valid[:12])).numpy();error=float(abs(w[:12]-expected).max());assert error<2e-6;replays[f'{arm}_{seed}']=error;weights[f'{arm}_{seed}']=w;seed_weights.append(w);del net,cpu
        weights[arm]=np.mean(np.stack(seed_weights).astype(float),0)
    weights['uniform']=valid/valid.sum(1,keepdims=True)
    for k in range(5):
        rng=np.random.default_rng(51100+k);w=weights['public_context'].copy()
        for q,n in enumerate(valid.sum(1)):w[q,:n]=w[q,rng.permutation(n)]
        weights[f'shuffle_{k}']=w
    dest=HERE/'evaluation/outer_weights.npz';np.savez_compressed(dest,**weights);pins=[R49/'inputs/queries.npz',R49/'predictions/public_scores.npz',R49/'inputs/candidates.parquet',R49/'inputs/evaluation_roster.parquet',R47/'predictions/features.npy',HERE/'SELECTION_FREEZE.json',HERE/'B_RESULTS.json',HERE/'B_REVIEW.json']
    save(HERE/'OUTER_PREDICTION_FREEZE.json',dict(utc=utc(),sha256=sha(dest),query_answers_read=False,files={p.relative_to(ROOT).as_posix():sha(p) for p in pins},cpu_gpu_replay=replays,sealed_read=False));log('OUTER_WEIGHTS_FROZEN',queries=N)

if __name__=='__main__':main()
