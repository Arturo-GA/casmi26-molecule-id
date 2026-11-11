"""Frozen public checkpoints, same spectra/candidates; no truth file access."""
import sys,importlib.util,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r49_common import *
sys.path.insert(0,str(R46))
from selector_model import settings,Selector,torch

@torch.inference_mode()
def main():
    assert not (HERE/'PREDICTION_FREEZE.json').exists();settings();disk();start=time.monotonic();state('INFERRING_PUBLIC_CHECKPOINTS',active_process=True,pid=os.getpid())
    for p,h in read(HERE/'RUN_FREEZE.json')['files'].items():assert sha(ROOT/p)==h,p
    cfg=read(R48/'cache/public_bundle/config.json');spec=importlib.util.spec_from_file_location('r49_public_model',R48/'cache/public_bundle/model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    a=loadz(HERE/'inputs/queries.npz');weights=loadz(HERE/'inputs/view_weights.npz');names=list(weights);fp_cpu=np.unpackbits(np.load(HERE/'inputs/candidate_fingerprints.npy'),axis=1).astype(np.float32);fp=torch.tensor(fp_cpu,device='cuda')
    paths=[HERE/'cache/best_validation_model.pt',R48/'cache/public_bundle/final_model.pt',R48/'cache/public0480/ours_bundle/final_model.pt'];model_names=['heldout','refit','long']
    scores=np.empty((3,len(names),int(a['candidate_offsets'][-1])),np.float64);raw_all=[];cpu_replays={};spectrum_offsets=[0]
    for mi,path in enumerate(paths):
        net=module.SpectrumCandidateModel(cfg).cuda();ck=torch.load(path,map_location='cpu',weights_only=True);net.load_state_dict(ck['state_dict']);net.eval().requires_grad_(False)
        molecule=torch.cat([net.encode_molecules(fp[lo:lo+4096]) for lo in range(0,len(fp),4096)])
        zz=[];pp=[]
        for lo in range(0,len(a['query']),32):
            hi=min(lo+32,len(a['query']));Z,P=net.encode_spectra(torch.tensor(a['peaks'][lo:hi],dtype=torch.float32,device='cuda'),torch.tensor(a['lengths'][lo:hi],dtype=torch.long,device='cuda'),torch.tensor(a['meta'][lo:hi],dtype=torch.float32,device='cuda'),torch.tensor(a['adduct'][lo:hi],dtype=torch.long,device='cuda'));zz.append(Z);pp.append(P)
        z=torch.cat(zz);p=torch.cat(pp);raw_parts=[];cpu=copy.deepcopy(net).cpu();maxerror=0.
        for q,mid in enumerate(a['query_ids']):
            vl,vh=a['view_offsets'][q:q+2];cl,ch=a['candidate_offsets'][q:q+2];fi=a['fp_indices'][cl:ch]
            raw=((z[vl:vh]@molecule[fi].T)/cfg['temperature']+cfg['fp_score_weight']*(p[vl:vh]@fp[fi].T/cfg['fp_bits'])).cpu().numpy();assert np.isfinite(raw).all();raw_parts.append(raw.ravel())
            if mi==0:spectrum_offsets.append(spectrum_offsets[-1]+raw.size)
            for wi,name in enumerate(names):
                w=weights[name][vl:vh].astype(float);w/=w.sum();scores[mi,wi,cl:ch]=w@raw.astype(float)
            if q<12:
                Z,P=cpu.encode_spectra(torch.tensor(a['peaks'][vl:vh],dtype=torch.float32),torch.tensor(a['lengths'][vl:vh],dtype=torch.long),torch.tensor(a['meta'][vl:vh],dtype=torch.float32),torch.tensor(a['adduct'][vl:vh],dtype=torch.long));F=torch.tensor(fp_cpu[fi]);expected=(Z@cpu.encode_molecules(F).T)/cfg['temperature']+cfg['fp_score_weight']*(P@F.T/cfg['fp_bits']);err=float(abs(expected.numpy()-raw).max());assert err<.001,(model_names[mi],q,err);maxerror=max(maxerror,err)
        cpu_replays[model_names[mi]]=maxerror;raw_all.append(np.concatenate(raw_parts));del net,cpu,z,p,molecule
    # Independently replay cached selected weights in twelve queries, all nine models.
    features=np.load(R47/'predictions/features.npy',mmap_mode='r');view=loadz(R47/'inputs/views.npz');selection=read(R46/'SELECTION_FREEZE.json');gate_errors={}
    for arm,record in selection['arms'].items():
        for seed,item in record['models'].items():
            path=ROOT/item['path'];assert sha(path)==item['sha256'];net=Selector(arm).cuda();net.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model']);net.eval();err=0.
            for q,outer in enumerate(a['outer_indices'][:12]):
                lo,hi=view['offsets'][outer:outer+2];x=np.zeros((1,6,346),np.float32);x[0,:hi-lo]=features[lo:hi];valid=np.arange(6)[None,:]<hi-lo
                w=net(torch.tensor(x,device='cuda'),torch.tensor(valid,device='cuda')).cpu().numpy()[0];vl,vh=a['view_offsets'][q:q+2];slots=a['source_weight_position'][vl:vh]-lo;w=w[slots].astype(float);w/=w.sum();err=max(err,float(abs(w-weights[f'{arm}_{seed}'][vl:vh]).max()))
            assert err<2e-6,(arm,seed,err);gate_errors[f'{arm}_{seed}']=err;del net
    dest=HERE/'predictions/public_scores.npz';np.savez_compressed(dest,scores=scores,per_spectrum=np.stack(raw_all),spectrum_offsets=np.array(spectrum_offsets),names=np.array(names),model_names=np.array(model_names),candidate_offsets=a['candidate_offsets'],query_ids=a['query_ids'])
    result=dict(utc=utc(),status='PREDICTIONS_FROZEN_BEFORE_TRUTH_JOIN',files={dest.name:sha(dest)},seconds=time.monotonic()-start,cpu_gpu_raw_score_replay_max_errors=cpu_replays,selector_replay_max_errors=gate_errors,cpu_threads=torch.get_num_threads(),peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3,sealed_read=False,whole_0480_stack=False,query_answers_read=False)
    save(HERE/'PREDICTION_FREEZE.json',result);state('READY_FOR_EVALUATION',active_process=False,pid=None);log('PREDICTIONS_FROZEN',**result)

if __name__=='__main__':main()
