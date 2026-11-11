"""Exact public model forward passes with uniform or fixed learned view weights."""
import sys,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r48_common import *
sys.path.insert(0,str(R46))
from selector_model import settings,torch
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

@torch.inference_mode()
def main():
    assert not (HERE/'PUBLIC_PREDICTION_FREEZE.json').exists();settings();start=time.monotonic();state('SCORING_PUBLIC_MODELS',active_process=True,pid=os.getpid())
    for p,h in read(HERE/'PUBLIC_RUN_FREEZE.json')['files'].items():assert sha(ROOT/p)==h,p
    cfg=read(HERE/'cache/public_bundle/config.json');spec=importlib.util.spec_from_file_location('r48_pinned_public_model',HERE/'cache/public_bundle/model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    packed=np.load(HERE/'inputs/public_candidate_fps.npy');fp=torch.tensor(np.unpackbits(packed,axis=1).astype(np.float32),device='cuda')
    gate=loadz(HERE/'cache/external_weights.npz');weight_names=[k for k in gate if k not in ('query','spectrum_ids','query_ids')]
    index={(str(gate['query_ids'][q]),str(sid)):i for i,(q,sid) in enumerate(zip(gate['query'],gate['spectrum_ids']))};assert len(index)==len(gate['query'])
    outputs={};replays={}
    for panel in ('external','fixture'):
        a=loadz(HERE/f'inputs/{panel}_queries.npz');frame=pd.read_parquet(HERE/f'inputs/{panel}_candidates.parquet');query_ids=a['query_ids'].tolist();names=weight_names if panel=='external' else ['uniform']
        spectral_rows=[np.flatnonzero(a['query']==q) for q in range(len(query_ids))];scores=np.zeros((2,len(names),len(frame)),np.float64);per_spectrum=[];spectrum_offsets=[0]
        for mi,model_name in enumerate(('public','long')):
            path=HERE/('cache/public_bundle/final_model.pt' if mi==0 else 'cache/public0480/ours_bundle/final_model.pt')
            net=module.SpectrumCandidateModel(cfg).cuda();ckpt=torch.load(path,map_location='cpu',weights_only=True);net.load_state_dict(ckpt['state_dict']);net.eval().requires_grad_(False)
            molecule=net.encode_molecules(fp)
            z=[];p=[]
            for lo in range(0,len(a['query']),32):
                hi=min(lo+32,len(a['query']));Z,P=net.encode_spectra(torch.tensor(a['peaks'][lo:hi],dtype=torch.float32,device='cuda'),torch.tensor(a['lengths'][lo:hi],dtype=torch.long,device='cuda'),torch.tensor(a['meta'][lo:hi],dtype=torch.float32,device='cuda'),torch.tensor(a['adduct'][lo:hi],dtype=torch.long,device='cuda'))
                z.append(Z);p.append(P)
            z=torch.cat(z);p=torch.cat(p);raw_scores=[]
            for q,mid in enumerate(query_ids):
                rows=spectral_rows[q];cl,ch=a['candidate_offsets'][q:q+2];fi=a['fp_indices'][cl:ch]
                raw=((z[rows]@molecule[fi].T)/cfg['temperature']+cfg['fp_score_weight']*(p[rows]@fp[fi].T/cfg['fp_bits'])).cpu().numpy()
                assert np.isfinite(raw).all();raw_scores.append(raw.ravel())
                if mi==0:spectrum_offsets.append(spectrum_offsets[-1]+raw.size)
                for wi,name in enumerate(names):
                    w=np.ones(len(rows),float) if name=='uniform' or panel=='fixture' else gate[name][[index[(str(mid),str(a['spectrum_ids'][r]))] for r in rows]].astype(float)
                    w/=w.sum();scores[mi,wi,cl:ch]=w@raw.astype(float)
            per_spectrum.append(np.concatenate(raw_scores));del net,z,p,molecule
        uniform_index=names.index('uniform')
        if panel=='external':
            expected=frame.neural_score.to_numpy(float);active=frame.neural_ok.to_numpy(bool)&frame.processed.to_numpy(bool)
            err=float(abs(scores[0,uniform_index,active]-expected[active]).max());assert err<=.001,('external original public score mismatch',err)
            replays['external_public']=err
        else:
            for mi,label in enumerate(('public','ours')):
                expected=pd.read_parquet(HERE/f'cache/public0480/neural_{label}.parquet').set_index(['molecule_id','smiles'])
                wanted=expected.reindex(pd.MultiIndex.from_frame(frame[['molecule_id','smiles']])).neural_score.to_numpy(float)
                err=float(abs(scores[mi,0]-wanted).max());assert err<=.001,(panel,label,err);replays['fixture_'+label]=err
        path=HERE/f'predictions/{panel}_public_scores.npz';np.savez_compressed(path,scores=scores,per_spectrum=np.stack(per_spectrum),spectrum_offsets=np.array(spectrum_offsets),names=np.array(names),candidate_offsets=a['candidate_offsets'],query_ids=a['query_ids'])
        outputs[path.name]=sha(path)
    result=dict(utc=utc(),status='PUBLIC_PREDICTIONS_FROZEN_BEFORE_LABEL_JOIN',files=outputs,uniform_score_replay_errors=replays,seconds=time.monotonic()-start,
        peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,cpu_threads=torch.get_num_threads(),query_truth_read=False,sealed_read=False,whole_0480_stack_executed=False)
    save(HERE/'PUBLIC_PREDICTION_FREEZE.json',result);state('READY_FOR_PUBLIC_COMPONENT_EVALUATION',active_process=False,pid=None);log('PUBLIC_PREDICTIONS_FROZEN',**result)

if __name__=='__main__':main()
