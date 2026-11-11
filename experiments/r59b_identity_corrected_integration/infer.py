"""Frozen public two-model GPU scores; no labels and no parquet dependency."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import torch

@torch.inference_mode()
def main():
    assert not (HERE/'SCORE_FREEZE.json').exists()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert torch.cuda.is_available();torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    for path,digest in read(HERE/'RUN_FREEZE.json')['files'].items():assert sha(ROOT/path)==digest,path
    prepared=read(HERE/'PREPARED.json')
    for name,digest in prepared['files'].items():assert sha(HERE/'inputs'/name)==digest,name
    started=time.monotonic();state('GPU_PUBLIC_SCORING',active_process=True,gpu=torch.cuda.get_device_name(0))
    cfg=read(PUBLIC/'config.json');model=module('r59_public_model',PUBLIC/'model.py')
    packed=np.load(HERE/'inputs/fingerprints.npy',allow_pickle=False)
    fp=torch.tensor(np.unpackbits(packed,axis=1).astype(np.float32),device='cuda')
    q=loadz(HERE/'inputs/queries.npz');count=int(q['candidate_offsets'][-1])
    scores=np.zeros((2,count),dtype=np.float64);replay=[]
    expected=np.load(HERE/'inputs/baseline_score_reference.npy',allow_pickle=False)
    base_positions=np.concatenate([np.arange(a,a+25) for a in q['candidate_offsets'][:-1]])
    for mi,bundle in enumerate((PUBLIC,LONG)):
        net=model.SpectrumCandidateModel(cfg).cuda()
        checkpoint=torch.load(bundle/'final_model.pt',map_location='cpu',weights_only=True)
        net.load_state_dict(checkpoint['state_dict']);net.eval().requires_grad_(False);del checkpoint
        encoded=[]
        for lo in range(0,len(fp),2048):encoded.append(net.encode_molecules(fp[lo:lo+2048]))
        molecule=torch.cat(encoded);del encoded
        z=[];p=[]
        for lo in range(0,len(q['query']),32):
            hi=min(lo+32,len(q['query']))
            Z,P=net.encode_spectra(torch.tensor(q['peaks'][lo:hi],dtype=torch.float32,device='cuda'),
                torch.tensor(q['lengths'][lo:hi],dtype=torch.long,device='cuda'),
                torch.tensor(q['meta'][lo:hi],dtype=torch.float32,device='cuda'),
                torch.tensor(q['adduct'][lo:hi],dtype=torch.long,device='cuda'))
            z.append(Z);p.append(P)
        z=torch.cat(z);p=torch.cat(p)
        for qi in range(512):
            rows=np.flatnonzero(q['query']==qi);a,b=map(int,q['candidate_offsets'][qi:qi+2]);ids=q['fp_indices'][a:b]
            raw=((z[rows]@molecule[ids].T)/cfg['temperature']+cfg['fp_score_weight']*(p[rows]@fp[ids].T/cfg['fp_bits'])).cpu().numpy()
            scores[mi,a:b]=raw.astype(np.float64).mean(axis=0)
        error=float(np.max(abs(scores[mi,base_positions]-expected[mi])))
        assert error<=.001,('Original candidate score replay failed',mi,error)
        replay.append(error);del net,molecule,z,p;torch.cuda.empty_cache()
        state('GPU_PUBLIC_SCORING',active_process=True,models_done=mi+1,models_total=2,replay_errors=replay)
    assert np.isfinite(scores).all()
    np.savez_compressed(HERE/'predictions/scores.npz',scores=scores,candidate_offsets=q['candidate_offsets'],query_ids=q['query_ids'])
    report=dict(status='PUBLIC_UNION_SCORES_FROZEN',utc=utc(),score_file_sha256=sha(HERE/'predictions/scores.npz'),
        seconds=time.monotonic()-started,baseline_replay_max_errors=replay,original_candidates_checked=12800,
        gpu=torch.cuda.get_device_name(0),peak_gpu_gib=float(torch.cuda.max_memory_allocated()/1024**3),cpu_threads=1,labels_read=False,model_updates=0)
    save(HERE/'SCORE_FREEZE.json',report);print(__import__('json').dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
