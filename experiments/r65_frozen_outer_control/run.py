import sys,os,time,gc,msvcrt,subprocess,traceback
from pathlib import Path
B=Path(__file__).resolve().parent;A=B.parent/'r65_local_evidence_pilot'
sys.path.insert(0,str(A))
import infer65 as a
import numpy as np,torch
c=a.c

def state(stage,**kw):a.save(B/'state.json',dict(experiment='R65-B',utc=a.utc(),stage=stage,**kw))

@torch.no_grad()
def prior(fp,feature,head):
    values=[]
    for lo in range(0,len(fp),512):
        bits=torch.as_tensor(np.unpackbits(np.asarray(fp[lo:lo+512]),axis=1).astype(np.float32)[None,:],device='cuda')
        base=torch.zeros((1,bits.shape[1]),device='cuda',dtype=torch.float64);z=torch.zeros((1,4096),device='cuda')
        score,_=head(bits,feature['global_mean'],feature['globals'],z,base);values.append(score[0].cpu().numpy())
    return np.concatenate(values)

@torch.no_grad()
def main():
    B.mkdir(exist_ok=True);lock=(B/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    assert not(B/'STARTED.json').exists(),'Reconcile existing run, never duplicate'
    began=time.monotonic();a.disk()
    pins=dict(a.read(A/'RUN_FREEZE.json')['files'])
    for n,h in a.read(A/'TRAINING_COMPLETE.json')['files'].items():pins[str((A/n).relative_to(a.ROOT))]=h
    for n,h in a.read(A/'SCORE_FREEZE.json')['files'].items():pins[str((A/n).relative_to(a.ROOT))]=h
    paths=[Path(__file__),B/'evaluate.py',B/'PROTOCOL.txt',A/'RESULTS.json',A/'REVIEW_AUDIT.json',A/'per_query.csv',a.R63/'transfer/outer_scores.npz']
    pins.update({str(p.relative_to(a.ROOT)):a.sha(p) for p in paths})
    for n,h in pins.items():assert a.sha(a.ROOT/n)==h,n
    a.save(B/'INPUT_FREEZE.json',dict(utc=a.utc(),files=pins,training=False,observed_development=True))
    a.save(B/'STARTED.json',dict(utc=a.utc(),pid=os.getpid()));state('PREPARING_FIT_CENTROID',active_process=True,pid=os.getpid())
    cfg,data,contract,encoder,heads=a.load()
    for name,h in heads.items():
        ck=torch.load(A/f'models/{name}_step2400.pt',map_location='cpu',weights_only=False);assert ck['step']==2400 and ck['arm']==name
        h.load_state_dict(ck['model']);h.eval().requires_grad_(False)
    fitpairs=np.load(a.R63/'inputs/fit_check_pairs.npy');vectors=[];maxreplay=0.
    fitlogits=np.load(a.R63/'predictions/2400_mass_fit_check.npy')
    for i,p in enumerate(fitpairs):
        f=a.encode(encoder,a.old.batch(data,p[None,:]),contract,np.zeros(2,int));vectors.append(f['globals'][0])
        maxreplay=max(maxreplay,float(np.max(abs(f['logits'][0].cpu().numpy()-fitlogits[i]))))
    centroid=torch.stack(vectors).mean(0);feature=dict(globals=[centroid],global_mean=centroid.mean(0,keepdim=True));del vectors,f
    np.save(B/'fit_centroid.npy',centroid.cpu().numpy());a.save(B/'CENTROID_FREEZE.json',dict(utc=a.utc(),fit_queries=128,file_sha256=a.sha(B/'fit_centroid.npy'),query_labels_read=False))
    fp=np.load(a.R35/'catalogue/fingerprints.npy',mmap_mode='r');groups=np.load(A/'inputs/catalogue_groups.npy');mass=np.load(A/'inputs/catalogue_mass.npy')
    order=np.argsort(mass,kind='stable');masses=mass[order];pc=prior(fp,feature,heads['global']);np.save(B/'catalogue_prior.npy',pc)
    pairs=np.load(a.R34/'inputs/development_pairs.npy');obs=a.loadnpz(a.R35/'inputs/development_observed.npz');logits=np.load(a.R63/'transfer/predictions/mass_outer.npy',mmap_mode='r')
    cached=a.loadnpz(a.R63/'transfer/outer_scores.npz');names=['frozen','linear','global','local','global_centroid'];buffers={n:[] for n in names};ids=[];offsets=[0];rawerr=0.;peaks=0
    for q,pair in enumerate(pairs):
        assert time.monotonic()-began<3600,'Bounded frozen inference, no automatic rerun'
        f=a.encode(encoder,a.old.batch(data,pair[None,:]),contract,np.zeros(2,int));maxreplay=max(maxreplay,float(np.max(abs(f['logits'][0].cpu().numpy()-logits[q]))));peaks+=f['peak_count']
        ix=a.window(masses,order,obs['neutral'][q],obs['precursor'][q],20);gi,inv=np.unique(groups[ix],return_inverse=True)
        values,_=a.score_representations(fp[ix],f,np.array(logits[q],copy=True),heads);values['global_centroid']=values['frozen']+pc[ix]
        lo,hi=cached['offsets'][q:q+2];assert np.array_equal(gi,cached['ids'][lo:hi])
        for name in names:
            v=np.full(len(gi),-np.inf);np.maximum.at(v,inv,values[name]);buffers[name].append(v)
            if name=='frozen' and len(v):rawerr=max(rawerr,float(np.max(abs(v-cached['mass'][lo:hi]))))
        ids.append(gi);offsets.append(offsets[-1]+len(gi))
        if q%128==0:state('FROZEN_OUTER_INFERENCE',active_process=True,pid=os.getpid(),queries_done=q,queries_total=4096,seconds=time.monotonic()-began)
    path=B/'outer_scores.npz';np.savez_compressed(path,ids=np.concatenate(ids),offsets=np.array(offsets),**{n:np.concatenate(v) for n,v in buffers.items()});files=[path,B/'fit_centroid.npy',B/'catalogue_prior.npy']
    del buffers,ids,cached
    # Only the new structure-only residual is computed externally; old native scores are reused.
    efp=np.load(a.R37/'inputs/fingerprints.npy');ep=prior(efp,feature,heads['global']);pools=a.read(a.R37/'inputs/candidate_pools.json')
    ez=np.load(a.R63/'transfer/predictions/mass_external_query.npy',mmap_mode='r');old=a.loadnpz(A/'external_scores.npz');fuse,_=a.public_functions();scores=[];orders=[];offsets=[0]
    for q,pool in enumerate(pools):
        reps=np.array(sorted({r for v in pool['identities'] for r in v['representations']}));where={int(r):i for i,r in enumerate(reps)}
        base=np.unpackbits(efp[reps],axis=1).astype(float)@np.asarray(ez[q],float);control=base+ep[reps]
        v=np.array([max(control[where[r]] for r in item['representations']) for item in pool['identities']]);frozen=np.array([max(base[where[r]] for r in item['representations']) for item in pool['identities']])
        lo,hi=old['offsets'][q:q+2];rawerr=max(rawerr,float(np.max(abs(frozen-old['frozen'][lo:hi]))));scores.append(v);orders.append(fuse(pool,v,'fp',.10));offsets.append(offsets[-1]+len(v))
    path=B/'external_centroid.npz';np.savez_compressed(path,offsets=np.array(offsets),scores=np.concatenate(scores),orders=np.concatenate(orders));files.append(path)
    assert rawerr<1e-8,rawerr;assert maxreplay<2e-4,maxreplay
    a.save(B/'SCORE_FREEZE.json',dict(utc=a.utc(),files={p.name:a.sha(p) for p in files},seconds=time.monotonic()-began,queries=4096,all_peaks=peaks,
        max_baseline_replay_error=rawerr,max_encoder_replay_error=maxreplay,peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3,no_query_labels_read=True,no_training=True))
    del heads,encoder,contract,data,f,h,feature,centroid;gc.collect();torch.cuda.empty_cache();state('CPU_EVALUATION',active_process=True,pid=os.getpid())
    subprocess.run([str(a.CPU),'-X','utf8','-I','-B',str(B/'evaluate.py')],cwd=a.ROOT,check=True,timeout=900)
    state('COMPLETE_AUDITED_FROZEN_OUTER',active_process=False,pid=os.getpid())
if __name__=='__main__':
    try:main()
    except Exception as exc:
        state('FAILED_INSPECT_NO_AUTORETRY',active_process=False,pid=os.getpid(),error=repr(exc),traceback=traceback.format_exc());raise
