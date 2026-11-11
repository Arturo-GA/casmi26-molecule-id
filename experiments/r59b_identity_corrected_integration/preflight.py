"""Small local GPU contract check; no fitting or query-answer access."""
import sys,sqlite3
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import torch

@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert torch.cuda.is_available();torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for p,h in read(HERE/'RUN_FREEZE.json')['files'].items():assert sha(ROOT/p)==h,p
    cfg=read(PUBLIC/'config.json');model=module('r59b_preflight_model',PUBLIC/'model.py')
    net=model.SpectrumCandidateModel(cfg);ckpt=torch.load(PUBLIC/'final_model.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(ckpt['state_dict']);net.eval().requires_grad_(False);del ckpt
    db=sqlite3.connect(f'file:{(ROOT/"experiments/r60_identity_contract/cache/raw_identity.sqlite").as_posix()}?mode=ro',uri=True)
    rows=db.execute('SELECT fp FROM identity ORDER BY smiles LIMIT 16').fetchall();db.close()
    fp=torch.tensor(np.unpackbits(np.stack([np.frombuffer(r[0],np.uint8) for r in rows]),axis=1).astype(np.float32))
    q=loadz(R48/'inputs/external_queries.npz');features=[torch.tensor(q[k][:4],dtype=d) for k,d in [('peaks',torch.float32),('lengths',torch.long),('meta',torch.float32),('adduct',torch.long)]]
    def score(net,fp,features):
        z,p=net.encode_spectra(*features);m=net.encode_molecules(fp)
        return z@m.T/cfg['temperature']+cfg['fp_score_weight']*(p@fp.T/cfg['fp_bits'])
    cpu=score(net,fp,features).numpy();gpu=score(net.cuda(),fp.cuda(),[x.cuda() for x in features]).cpu().numpy()
    err=float(np.max(abs(cpu-gpu)));assert err<=.001 and np.isfinite(gpu).all(),err
    raw=np.zeros((2,125));assert np.array_equal(fused_order(raw,25,True),np.arange(25));assert fused_order(raw,25,False)[0]==0
    save(HERE/'PREFLIGHT.json',dict(status='PASS',utc=utc(),cpu_gpu_max_abs_error=err,comparisons=64,
        gpu=torch.cuda.get_device_name(0),peak_gpu_gib=float(torch.cuda.max_memory_allocated()/1024**3),
        pinned_models_verified=True,original_scoring_code_preserved=True,labels_read=False,free_disk_gib=disk()))
    print(read(HERE/'PREFLIGHT.json'),flush=True)

if __name__=='__main__':main()
