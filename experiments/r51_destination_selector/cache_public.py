"""Frozen held-out public scorer, query/candidate arrays only; no labels."""
import sys,importlib.util,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r51_common import *
sys.path.insert(0,str(R46));from selector_model import settings,torch

@torch.inference_mode()
def main():
    assert not (HERE/'PUBLIC_CACHE_READY.json').exists();settings();start=time.monotonic();disk();state('CACHING_FROZEN_PUBLIC_SCORES',active_process=True,pid=os.getpid())
    for p,h in read(HERE/'INPUT_FREEZE.json')['files'].items():assert sha(ROOT/p)==h,p
    path=R49/'cache/best_validation_model.pt';assert sha(path)=='969d13443fcf168eae1e00e56a8e0ae87dcb16f337cb6dbac959e7cd218f089c'
    cfg=read(R48/'cache/public_bundle/config.json');spec=importlib.util.spec_from_file_location('r51_public_scorer',R48/'cache/public_bundle/model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    net=module.SpectrumCandidateModel(cfg).cuda();net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict']);net.eval().requires_grad_(False);cpu=copy.deepcopy(net).cpu()
    packed=np.load(HERE/'inputs/public_fingerprints.npy');Fcpu=np.unpackbits(packed,axis=1).astype(np.float32);F=torch.tensor(Fcpu,device='cuda');M=torch.cat([net.encode_molecules(F[i:i+4096]) for i in range(0,len(F),4096)])
    reports={};files={}
    for panel in ('fit','A','B'):
        a=loadz(HERE/f'inputs/{panel}_queries.npz');zs=[];ps=[]
        for lo in range(0,len(a['lengths']),32):
            hi=lo+32;Z,P=net.encode_spectra(torch.tensor(a['peaks'][lo:hi],device='cuda',dtype=torch.float32),torch.tensor(a['lengths'][lo:hi],device='cuda',dtype=torch.long),torch.tensor(a['meta'][lo:hi],device='cuda',dtype=torch.float32),torch.tensor(a['adduct'][lo:hi],device='cuda',dtype=torch.long));zs.append(Z);ps.append(P)
        z=torch.cat(zs);p=torch.cat(ps);out=np.zeros((int(a['candidate_offsets'][-1]),6),np.float64);error=0.
        for q in range(len(a['view_offsets'])-1):
            vl,vh=a['view_offsets'][q:q+2];cl,ch=a['candidate_offsets'][q:q+2];fi=a['fp_indices'][cl:ch];raw=((z[vl:vh]@M[fi].T)/cfg['temperature']+cfg['fp_score_weight']*(p[vl:vh]@F[fi].T/cfg['fp_bits'])).cpu().numpy();assert np.isfinite(raw).all();out[cl:ch,:vh-vl]=raw.T
            if q<12:
                Z,P=cpu.encode_spectra(torch.tensor(a['peaks'][vl:vh],dtype=torch.float32),torch.tensor(a['lengths'][vl:vh],dtype=torch.long),torch.tensor(a['meta'][vl:vh],dtype=torch.float32),torch.tensor(a['adduct'][vl:vh],dtype=torch.long));fp=torch.tensor(Fcpu[fi]);check=(Z@cpu.encode_molecules(fp).T)/cfg['temperature']+cfg['fp_score_weight']*(P@fp.T/cfg['fp_bits']);err=float(abs(check.numpy()-raw).max());assert err<.001;error=max(error,err)
        dest=HERE/f'cache/{panel}_public_scores.npy';np.save(dest,out);files[dest.relative_to(HERE).as_posix()]=sha(dest);reports[panel]=dict(queries=len(a['view_offsets'])-1,candidates=len(out),spectra=len(a['lengths']),cpu_gpu_error=error)
    result=dict(utc=utc(),status='PUBLIC_SCORE_CACHE_READY',panels=reports,files=files,seconds=time.monotonic()-start,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,cpu_threads=torch.get_num_threads(),new_weights_fitted=False,sealed_read=False)
    save(HERE/'PUBLIC_CACHE_READY.json',result);state('READY_FOR_MATCHED_TRAINING_CACHE',active_process=False,pid=None);log('PUBLIC_CACHE_READY',**result)

if __name__=='__main__':main()
