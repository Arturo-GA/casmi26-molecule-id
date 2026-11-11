import sys,os,time,gc,msvcrt,subprocess,traceback,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtimec import *
os.environ['CUDA_CACHE_PATH']=str(C/'cache/cuda')

def preflight():
    assert not(C/'PREFLIGHT.json').exists()
    verify(); began=time.monotonic()
    cfg,data,contract,encoder,heads,digests=load(include_reused=True)
    encoder_digest=a.old.old.digest_model(encoder)
    pairs,bounds,candidates,positive=get_inputs()
    opts=optimizers(heads,cfg)
    archived=[json.loads(line)['arms']['global'] for line in (A/'training.jsonl').read_text().splitlines()[:3]]
    replay=[]; maximum_loss_error=maximum_gradient_error=feature_error=0.
    for step in range(3):
        lo,hi=map(int,bounds[step:step+2]); batch=a.old.batch(data,pairs[lo:hi],fit=True)
        feature=encode(encoder,batch,contract,np.repeat(np.arange(hi-lo),2))
        if step==0:
            original=a.encode(encoder,batch,contract,np.repeat(np.arange(hi-lo),2))
            for key in ('global_mean','logits','spectrum_logits'):
                feature_error=max(feature_error,float((original[key]-feature[key]).abs().max()))
            for old,new in zip(original['globals'],feature['globals']):
                feature_error=max(feature_error,float((old-new).abs().max()))
            assert feature_error==0,feature_error
            del original
        target=a.training_target(contract,data,pairs[lo:hi],candidates[lo:hi],positive[lo:hi])
        record=a.update(heads,opts,feature,target,cfg,discarded=True)
        actual=record['query_65065']; expected=archived[step]
        le=abs(actual['ranking_loss']-expected['ranking_loss'])
        ge=abs(actual['gradient_norm']-expected['gradient_norm'])
        maximum_loss_error=max(maximum_loss_error,le);maximum_gradient_error=max(maximum_gradient_error,ge)
        assert le<2e-6 and ge<2e-5,(step,actual,expected)
        if step==0:
            assert max(r['ranking_loss'] for r in record.values())-min(r['ranking_loss'] for r in record.values())<1e-12
        replay.append(record)
    # Real, trained technical heads: the null residual must ignore every query input.
    with torch.no_grad():
        fp=target['fp'][:4]; gm=feature['global_mean'][:4]; contexts=feature['globals'][:4]
        logits=feature['logits'][:4]; base=torch.einsum('bd,bkd->bk',logits.double(),fp.double())
        invariant=permutation_error=0.; query_effect=0.
        for seed in SEEDS:
            p=heads[f'prior_{seed}'];q=heads[f'query_{seed}']
            s,r=p(fp,gm,contexts,logits,base)
            changed,rr=p(fp,gm.flip(0)*3,[v.flip(0)*7 for v in contexts[::-1]],logits.flip(0)*5,base+123.)
            invariant=max(invariant,float((rr-r).abs().max()))
            assert torch.equal(rr,r)
            assert float((changed-s-123.).abs().max())<1e-9
            perm=torch.arange(fp.shape[1]-1,-1,-1,device='cuda')
            permuted,_=p(fp[:,perm],gm,contexts,logits,base[:,perm])
            permutation_error=max(permutation_error,float((permuted-s[:,perm]).abs().max()))
            _,qr=q(fp,gm,contexts,logits,base)
            _,qr2=q(fp,gm.flip(0),contexts[::-1],logits.flip(0),base)
            query_effect=max(query_effect,float((qr-qr2).abs().max()))
        assert permutation_error<2e-4 and query_effect>1e-8
    # Largest archived packed batch: bounded-resource plumbing only, discarded.
    bi=2126;lo,hi=map(int,bounds[bi:bi+2]);batch=a.old.batch(data,pairs[lo:hi],fit=True)
    feature=encode(encoder,batch,contract,np.repeat(np.arange(hi-lo),2))
    target=a.training_target(contract,data,pairs[lo:hi],candidates[lo:hi],positive[lo:hi])
    five={k:v for k,v in heads.items() if k in NEW_ARMS}
    start=time.monotonic();a.update(five,{k:opts[k] for k in five},feature,target,cfg,discarded=True)
    torch.cuda.synchronize();five_update_seconds=time.monotonic()-start
    # Replay the reused endpoint on actual candidates in both data domains.
    from inferc import score,loadnpz,window,external_batch
    reused=a.Compatibility(cfg['width']).to('cuda')
    reused.load_state_dict(torch.load(A/'models/global_step2400.pt',map_location='cpu',weights_only=False)['model'])
    reused.eval(); endpoint_error=0.;baseline_error=0.
    fp_store=np.load(c.R35/'catalogue/fingerprints.npy',mmap_mode='r')
    groups=np.load(A/'inputs/catalogue_groups.npy');mass=np.load(A/'inputs/catalogue_mass.npy')
    sort=np.argsort(mass,kind='stable');masses=mass[sort]
    pp=np.load(c.R34/'inputs/development_pairs.npy');obs=loadnpz(c.R35/'inputs/development_observed.npz')
    z=np.load(c.R63/'transfer/predictions/mass_outer.npy',mmap_mode='r');ref=loadnpz(B/'outer_scores.npz')
    for i in (0,1,17,255):
        f=encode(encoder,a.old.batch(data,pp[i:i+1]),contract,np.zeros(2,int))
        ix=window(masses,sort,obs['neutral'][i],obs['precursor'][i],20);gi,inv=np.unique(groups[ix],return_inverse=True)
        values,_=score(fp_store[ix],f,z[i],dict(global_replay=reused))
        lo,hi=ref['offsets'][i:i+2];assert np.array_equal(gi,ref['ids'][lo:hi])
        for name,old in [('global_replay','global'),('frozen','frozen')]:
            v=np.full(len(gi),-np.inf);np.maximum.at(v,inv,values[name])
            error=float(np.max(abs(v-ref[old][lo:hi]))) if len(v) else 0.
            if old=='global':endpoint_error=max(endpoint_error,error)
            else:baseline_error=max(baseline_error,error)
    x=loadnpz(c.R37/'inputs/spectra.npz');pools=c.read(c.R37/'inputs/candidate_pools.json')
    efp=np.load(c.R37/'inputs/fingerprints.npy');ez=np.load(c.R63/'transfer/predictions/mass_external_query.npy',mmap_mode='r')
    eref=loadnpz(A/'external_scores.npz')
    for i in (0,17):
        rows=np.flatnonzero(x['query']==i);f=encode(encoder,external_batch(x,rows),contract,np.zeros(len(rows),int))
        pool=pools[i];reps=np.array(sorted({r for item in pool['identities'] for r in item['representations']}),int)
        where={int(r):j for j,r in enumerate(reps)};values,_=score(efp[reps],f,ez[i],dict(global_replay=reused))
        v=np.array([max(values['global_replay'][where[r]] for r in item['representations']) for item in pool['identities']])
        lo,hi=eref['offsets'][i:i+2];endpoint_error=max(endpoint_error,float(np.max(abs(v-eref['global'][lo:hi]))))
    assert endpoint_error<2e-4 and baseline_error<1e-8,(endpoint_error,baseline_error)
    assert a.old.old.digest_model(encoder)==encoder_digest and all(p.grad is None for p in encoder.parameters())
    assert torch.cuda.max_memory_reserved()/1024**3<=6
    result=dict(status='PASS_DISCARDED_TECHNICAL_UPDATES',utc=c.utc(),seconds=time.monotonic()-began,
        paired_initial_digests=digests,parameters={k:sum(p.numel() for p in h.parameters()) for k,h in heads.items()},
        no_hook_feature_error=feature_error,original_first3_loss_error=maximum_loss_error,
        original_first3_gradient_error=maximum_gradient_error,prior_query_invariance_error=invariant,
        candidate_permutation_error=permutation_error,query_path_effect=query_effect,
        reused_endpoint_error=endpoint_error,baseline_error=baseline_error,five_head_update_seconds=five_update_seconds,
        peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3,technical_updates_discarded=True,
        encoder_unchanged=True,prepared_sha256=c.sha(C/'PREPARED.json'),technical_records=replay)
    c.save(C/'PREFLIGHT.json',result);state('PREFLIGHT_PASSED',active_process=False)
    print(json.dumps({k:v for k,v in result.items() if k!='technical_records'}),flush=True)

def train():
    lock=(C/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    assert not(C/'STARTED.json').exists(),'No duplicate or blind restart'
    verify('RUN_FREEZE.json');verify()
    assert c.read(C/'PREFLIGHT.json')['status']=='PASS_DISCARDED_TECHNICAL_UPDATES'
    began=time.monotonic();cfg,data,contract,encoder,heads,digests=load()
    assert digests==c.read(C/'PREFLIGHT.json')['paired_initial_digests']
    assert tuple(heads)==NEW_ARMS
    encoder_digest=a.old.old.digest_model(encoder)
    pairs,bounds,candidates,positive=get_inputs();opts=optimizers(heads,cfg)
    c.save(C/'STARTED.json',dict(utc=c.utc(),pid=os.getpid(),run_freeze_sha256=c.sha(C/'RUN_FREEZE.json'),
                               initial_digests=digests,trained_arms=list(heads),reused_arm='query_65065'))
    update_cycle('TRAINING',True,launch_utc=c.utc(),pid=os.getpid())
    state('TRAINING',active_process=True,pid=os.getpid(),step=0,total_steps=2400)
    views=0
    with (C/'training.jsonl').open('x',encoding='utf-8') as stream:
        for step,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:]),1):
            assert time.monotonic()-began<cfg['max_runtime_seconds']
            batch=a.old.batch(data,pairs[lo:hi],fit=True)
            f=encode(encoder,batch,contract,np.repeat(np.arange(hi-lo),2))
            t=a.training_target(contract,data,pairs[lo:hi],candidates[lo:hi],positive[lo:hi])
            records=a.update(heads,opts,f,t,cfg)
            views+=2*int(hi-lo)
            event=dict(step=step,utc=c.utc(),elapsed_seconds=time.monotonic()-began,views=views,arms=records)
            stream.write(json.dumps(event)+'\n');del f,t,batch
            if step%50==0:
                c.disk();stream.flush()
                assert torch.cuda.max_memory_reserved()/1024**3<=6
                state('TRAINING',active_process=True,pid=os.getpid(),step=step,total_steps=2400,elapsed_seconds=event['elapsed_seconds'])
                print(json.dumps(event),flush=True)
    assert step==2400 and views==75642 and a.old.old.digest_model(encoder)==encoder_digest
    assert all(p.grad is None for p in encoder.parameters())
    folder=C/'models';folder.mkdir(exist_ok=True);files={}
    for name,head in heads.items():
        path=folder/f'{name}_step2400.pt'
        torch.save(dict(model=head.state_dict(),arm=name,step=2400,encoder_sha256=cfg['encoder_sha256'],
                        run_freeze_sha256=c.sha(C/'RUN_FREEZE.json')),path)
        files[str(path.relative_to(C))]=c.sha(path)
    c.save(C/'TRAINING_COMPLETE.json',dict(utc=c.utc(),seconds=time.monotonic()-began,steps=step,
        views_per_arm=views,encoder_unchanged=True,files=files,reused_checkpoint_sha256=c.sha(A/'models/global_step2400.pt'),
        peak_gpu_gib=torch.cuda.max_memory_reserved()/1024**3))
    del opts;gc.collect();torch.cuda.empty_cache()
    from inferc import infer
    infer(data,contract,encoder,heads)
    del data,contract,encoder,heads,head;gc.collect();torch.cuda.empty_cache()
    state('CPU_EVALUATION',active_process=True,pid=os.getpid())
    subprocess.run([str(c.CPU),'-X','utf8','-I','-B',str(C/'evaluatec.py')],cwd=c.ROOT,check=True,timeout=900)
    state('COMPLETE_MATCHED_TRAINED_PRIOR_CONTROL',active_process=False,pid=os.getpid(),results='RESULTS.json')

if __name__=='__main__':
    try:
        if sys.argv[1]=='preflight':preflight()
        elif sys.argv[1]=='train':train()
        else:raise ValueError('Expected preflight or train')
    except Exception as exc:
        state('FAILED_INSPECT_NO_AUTORETRY',active_process=False,pid=os.getpid(),error=repr(exc),traceback=traceback.format_exc())
        raise

