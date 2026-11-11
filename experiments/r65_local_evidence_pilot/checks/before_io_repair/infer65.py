"""All inference is query-only; freeze candidate scores before any label join."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime65 import *
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
sys.path.append(str(R35))
from retrieval import SHIFTS,window
from transfer_run import external_batch
from transfer_evaluate import public_functions

def loadnpz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

@torch.no_grad()
def score_representations(packed,features,archived_logits,heads,swapped_peaks=None):
    assert len(features['globals'])==1
    base=[];scores={a:[] for a in ARMS};scores['frozen']=[]
    if swapped_peaks is not None:scores['local_swap']=[]
    maximum_residual=0.
    for lo in range(0,len(packed),64):
        bits=np.unpackbits(np.asarray(packed[lo:lo+64]),axis=1).astype(np.float32)
        raw=bits.astype(float)@np.asarray(archived_logits,float)
        rawtensor=torch.as_tensor(raw[None,:],device='cuda',dtype=torch.float64);ft=torch.as_tensor(bits[None,:,:],device='cuda')
        z=torch.as_tensor(np.asarray(archived_logits)[None,:],device='cuda',dtype=torch.float32)
        scores['frozen'].append(raw)
        for a,h in heads.items():
            out,res=h(ft,features['global_mean'],contexts(features,a),z,rawtensor)
            assert torch.isfinite(out).all();scores[a].append(out[0].cpu().numpy())
            maximum_residual=max(maximum_residual,float(res.abs().max()) if res.numel() else 0.)
        if swapped_peaks is not None:
            out,_=heads['local'](ft,features['global_mean'],contexts(features,'local',local_override=swapped_peaks),z,rawtensor)
            scores['local_swap'].append(out[0].cpu().numpy())
    return {a:np.concatenate(v) if v else np.array([],float) for a,v in scores.items()},maximum_residual

@torch.no_grad()
def infer(cfg,data,contract,encoder,heads):
    began=time.monotonic();assert not(HERE/'SCORE_FREEZE.json').exists();encoder.eval()
    for h in heads.values():h.eval()
    cat=pd.read_parquet(R35/'catalogue/representations.parquet');fp=np.load(R35/'catalogue/fingerprints.npy',mmap_mode='r')
    keys,groups=np.unique(cat.key.to_numpy(),return_inverse=True);mass=cat.mass.to_numpy();sort=np.argsort(mass,kind='stable');masses=mass[sort]
    positions=np.load(R63/'inputs/internal_positions.npy');observed=loadnpz(R35/'inputs/internal_observed.npz')
    ip=np.load(R63/'inputs/internal_pairs.npy');fitp=np.load(R63/'inputs/fit_check_pairs.npy')
    obs=pd.read_parquet(R32/'data/packed_metadata.parquet',columns=['precursor_mz','adduct'])
    shift=np.array([SHIFTS[a] for a in read(R32/'target_contract.json')['adducts']]);pre=obs.precursor_mz.to_numpy()[fitp];neu=pre-shift[obs.adduct.to_numpy()[fitp]]
    panels={'internal':(ip,observed['precursor'][positions],observed['neutral'][positions]),'fit_check':(fitp,pre,neu)}
    valid=np.load(R63/'inputs/swap_valid.npy');donor=np.load(R63/'inputs/swap_pairs.npy');donors={int(q):p for q,p in zip(np.flatnonzero(valid),donor)}
    outputs=[];max_replay=0.;resmax=0.;counts={};own_baseline={}
    for panel,(pairs,pre,neutral) in panels.items():
        archived=np.load(R63/f'predictions/2400_mass_{panel}.npy',mmap_mode='r')
        arms=list(ARMS)+['frozen']+(['local_swap'] if panel=='internal' else []);buffers={a:[] for a in arms};allids=[];offsets=[0];npeaks=0
        for q,pair in enumerate(pairs):
            assert time.monotonic()-began<3600,'Inference exceeded one hour: retain trained heads, no retraining'
            b=old.batch(data,pair[None,:]);features=encode(encoder,b,contract,np.array([0,0]))
            max_replay=max(max_replay,float(np.max(abs(features['logits'][0].cpu().numpy()-archived[q]))));npeaks+=features['peak_count']
            swapped=None
            if panel=='internal' and q in donors:
                db=old.batch(data,donors[q][None,:]);df=encode(encoder,db,contract,np.array([0,0]));swapped=df['peaks'];del db,df
            ix=window(masses,sort,neutral[q],pre[q],20);ids,inv=np.unique(groups[ix],return_inverse=True)
            values,r=score_representations(fp[ix],features,archived[q],heads,swapped);resmax=max(resmax,r)
            if panel=='internal' and 'local_swap' not in values:values['local_swap']=values['local']
            for a in arms:
                grouped=np.full(len(ids),-np.inf);np.maximum.at(grouped,inv,values[a]);assert np.isfinite(grouped).all();buffers[a].append(grouped)
            allids.append(ids);offsets.append(offsets[-1]+len(ids));del features,b,swapped
            if q%64==0:state('FROZEN_INFERENCE',active_process=True,pid=os.getpid(),panel=panel,queries_done=q,queries_total=len(pairs),seconds=time.monotonic()-began)
        path=HERE/f'{panel}_scores.npz';np.savez_compressed(path,ids=np.concatenate(allids),offsets=np.array(offsets),**{a:np.concatenate(v) for a,v in buffers.items()});outputs.append(path)
        counts[panel]=dict(queries=len(pairs),identity_candidate_rows=offsets[-1],all_peaks=npeaks)
        print('SCORES_FROZEN',panel,counts[panel],flush=True)
    # Historical public candidate context, with the original support/protection policy.
    x=loadnpz(R37/'inputs/spectra.npz');pools=read(R37/'inputs/candidate_pools.json');efp=np.load(R37/'inputs/fingerprints.npy')
    archived=np.load(R63/'transfer/predictions/mass_external_query.npy',mmap_mode='r')
    spectral=np.load(R63/'transfer/predictions/mass_external_spectral.npy',mmap_mode='r');reference=loadnpz(HERE.parent/'r63_external_component_audit/scores.npz')
    fuse,_=public_functions();arms=list(ARMS)+['frozen'];buffers={a:[] for a in arms};orders={a:[] for a in arms};offsets=[0];rawerr=0.;peakn=0
    for q,pool in enumerate(pools):
        assert time.monotonic()-began<3600
        rows=np.flatnonzero(x['query']==q);features=encode(encoder,external_batch(x,rows),contract,np.zeros(len(rows),int));peakn+=features['peak_count']
        max_replay=max(max_replay,float(np.max(abs(features['spectrum_logits'].cpu().numpy()-spectral[rows]))))
        reps=np.array(sorted({r for v in pool['identities'] for r in v['representations']}),int);where={int(r):j for j,r in enumerate(reps)}
        values,r=score_representations(efp[reps],features,archived[q],heads);resmax=max(resmax,r)
        lo,hi=reference['offsets'][q:q+2]
        for a in arms:
            val=np.array([max(values[a][where[r]] for r in item['representations']) for item in pool['identities']]);buffers[a].append(val)
            order=fuse(pool,val,'fp',.10);assert order[0]==0;orders[a].append(order)
            if a=='frozen':rawerr=max(rawerr,float(np.max(abs(val-reference['mass'][lo:hi]))))
        offsets.append(offsets[-1]+len(pool['identities']))
        if q%64==0:state('FROZEN_INFERENCE',active_process=True,pid=os.getpid(),panel='external512',queries_done=q,queries_total=512,seconds=time.monotonic()-began)
    for tag,values in [('external_scores',buffers),('external_orders',orders)]:
        path=HERE/f'{tag}.npz';np.savez_compressed(path,offsets=np.array(offsets),**{a:np.concatenate(v) for a,v in values.items()});outputs.append(path)
    counts['external512']=dict(queries=512,spectra=len(x['query']),all_peaks=peakn,identity_candidate_rows=offsets[-1])
    assert max_replay<2e-4,max_replay;assert rawerr<1e-8,rawerr
    result=dict(status='ALL_SCORES_FROZEN_BEFORE_LABEL_JOIN',utc=utc(),seconds=time.monotonic()-began,files={p.name:sha(p) for p in outputs},
                counts=counts,encoder_logit_replay_max_error=max_replay,archived_candidate_score_max_error=rawerr,maximum_abs_correction=resmax,
                no_labels_read=True,no_reserved_read=True,alpha=.10,alpha_search=False,peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3)
    assert result['peak_gpu_gib']<=6
    save(HERE/'SCORE_FREEZE.json',result);print('INFERENCE_COMPLETE',result['seconds'],flush=True)
