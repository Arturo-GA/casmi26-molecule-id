def verified():
    manifest=read(HERE/'build_manifest.json');assert sha(__file__)==manifest['kernel_sha256']
    for name,expected in manifest['pins'].items():assert sha(ROOT.parent/name)==expected,name
    ext=read(INPUT/'manifest.json');assert ext['R6_R10_identity_formula_scaffold_overlap']==0
    for name,value in ext['files'].items():assert sha(INPUT/name)==value,name
    r6=ROOT/'r6_multiview_transfer_gpu/upload'
    for name,value in read(r6/'input_manifest.json')['files'].items():assert sha(r6/name)==value,name
    return manifest

@torch.inference_mode()
def encode_views(module,seed,a,device,deadline,label):
    model=module.Model('late').to(device);ck=torch.load(ROOT/f'r6_multiview_transfer_gpu/remote_output/model_late_{seed}.pt',map_location=device,weights_only=True)
    model.load_state_dict(ck['state_dict']);model.eval();del ck;values=[]
    for start in range(0,len(a['spectra']),32):
        guard(deadline);end=start+32;p,m,v=(torch.tensor(a[k][start:end],device=device) for k in ('spectra','metadata','view_valid'))
        with torch.autocast(device_type='cuda',dtype=torch.float16):z,_=model.spectrum(p,m,v)
        values.append(F.normalize(z.float(),dim=-1).cpu().numpy())
        if start%4096==0:log(f'ENCODE {label} {seed} {start}/{len(a["spectra"])}')
    z=np.concatenate(values);meta=(a['metadata']*a['view_valid'][:,:,None]).sum(1)/a['view_valid'].sum(1)[:,None]
    result=np.c_[z,meta].astype(np.float32);assert np.isfinite(result).all();del model;torch.cuda.empty_cache();return result

@torch.inference_mode()
def baseline(r11,seed,qids,device):
    config=dict(r6=str(ROOT/'r6_multiview_transfer_gpu/upload'),r8=str(ROOT/'r8_physical_evidence_gpu/upload'),cache=str(ROOT/'r11_physical_controls_local_gpu/cache'))
    cache=r11.OriginalCache(config,seed,device);flat=np.concatenate([np.arange(cache.offsets[i],cache.offsets[i+1]) for i in qids]);q=np.repeat(qids,cache.counts[qids]);res=[]
    model=r11.Head().to(device);ck=torch.load(ROOT/f'r8_physical_evidence_gpu/remote_output/model_differential_{seed}.pt',map_location=device,weights_only=True);model.load_state_dict(ck['state_dict']);model.eval()
    for start in range(0,len(flat),2048):res.append(model(cache.batch(q[start:start+2048],flat[start:start+2048],'differential')).cpu().numpy())
    result=np.array(cache.base[flat])+np.concatenate(res);is_eval=np.array([cache.panel[i]['split']!='validation' for i in qids]);mask=np.repeat(is_eval,cache.counts[qids])
    with np.load(ROOT/f'r11_physical_controls_local_gpu/results/evaluation_differential_{seed}.npz') as old:
        np.testing.assert_array_equal(old['ids'],qids[is_eval]);drift=float(np.abs(result[mask]-old['scores']).max());assert drift<2e-5,drift
    save(f'baseline_audit_{seed}.json',dict(status='PASS',max_score_drift_vs_R11=drift,candidates_unchanged=True))
    del cache,model,ck;torch.cuda.empty_cache();return result

def benchmark(x,fp,y,mask,groups,fit,val,device,deadline):
    seed_all(13109);measure={}
    for name in HEADS:
        xx=fp if name=='structure' else x.clone() if name=='metadata' else x
        if name=='metadata':xx[:,:384]=0
        yy=fp if name=='fingerprint' else y;mm=None if name=='fingerprint' else mask
        model=Classifier(xx.shape[1],yy.shape[1]).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);ids=fit[:BATCH]
        for _ in range(2):train_step(model,opt,xx[ids].float(),yy[ids],mm[ids] if mm is not None else None,groups)
        torch.cuda.synchronize();t=time.monotonic()
        for _ in range(6):train_step(model,opt,xx[ids].float(),yy[ids],mm[ids] if mm is not None else None,groups)
        torch.cuda.synchronize();step_seconds=(time.monotonic()-t)/6
        t=time.monotonic();validation_loss(model,xx.float(),yy,mm,groups,val);seconds_val=time.monotonic()-t
        measure[name]=dict(step_seconds=step_seconds,validation_seconds=seconds_val,epoch_seconds=1.5*(math.ceil(len(fit)/BATCH)*step_seconds+seconds_val))
        del model,opt;torch.cuda.empty_cache()
    estimate=3*60*sum(v['epoch_seconds'] for v in measure.values())+600
    report=dict(status='PASS',models=12,max_epochs=60,measurements=measure,estimated_upper_remaining_seconds=estimate,hard_timeout_seconds=10800)
    save('resource_plan.json',report);log('RESOURCE PLAN '+json.dumps(report));assert estimate<deadline-time.time(),'Matched full experiment exceeds budget'

def permutation(meta,is_cal):
    rng=np.random.default_rng(13103);out=np.arange(len(meta));neutral=np.floor(meta[:,1]*1000/50).astype(int);ad=np.argmax(meta[:,7:],axis=1)
    bins={}
    for i,key in enumerate(zip(is_cal.tolist(),neutral.tolist(),ad.tolist())):bins.setdefault(key,[]).append(i)
    for ids in bins.values():out[ids]=rng.permutation(ids)
    assert np.array_equal(is_cal,is_cal[out]) and np.array_equal(neutral,neutral[out]) and np.array_equal(ad,ad[out])
    save('permutation_audit.json',dict(status='PASS',queries=len(out),moved=int(np.sum(out!=np.arange(len(out)))),singleton_queries=sum(len(v)==1 for v in bins.values()),mass_bin_da=50,calibration_evaluation_separate=True))
    return out

@torch.inference_mode()
def score_aux(seed,x,catalogue_fp,cids,offsets,prior,group_ids,perm,device,deadline):
    q=torch.tensor(x,device=device);qm=q.clone();qm[:,:384]=0
    hf=load_head('families',seed,device);hm=load_head('metadata',seed,device);hs=load_head('structure',seed,device);hb=load_head('fingerprint',seed,device)
    pf=probabilities(hf,q);pm=probabilities(hm,qm);pb=probabilities(hb,q)
    safe=pf.clamp(1e-6,1-1e-6);confidence=1-(-(safe*safe.log()+(1-safe)*(1-safe).log())).mean(1)/math.log(2)
    unique=np.unique(cids);cf=probabilities(hs,catalogue_fp[torch.tensor(unique,device=device)].float())
    inv=np.full(len(catalogue_fp),-1,np.int64);inv[unique]=np.arange(len(unique));qi=np.repeat(np.arange(len(x)),np.diff(offsets))
    p=torch.tensor(prior,device=device);g=np.asarray(group_ids);gw=np.array([1/np.sum(g==v) for v in g],np.float32)
    scale=torch.tensor(np.sqrt(gw),device=device)/torch.sqrt(p*(1-p)+.02)
    def family_vector(a):return F.normalize((a-p)*scale,dim=-1)
    pf=family_vector(pf);pm=family_vector(pm);cf=family_vector(cf);pp=pf[torch.tensor(perm,device=device)]
    output={arm:np.empty(len(cids),np.float32) for arm in ARMS}
    for start in range(0,len(cids),1024):
        guard(deadline);end=start+1024;row=torch.tensor(qi[start:end],device=device);mid=torch.tensor(cids[start:end],device=device,dtype=torch.long);ci=torch.tensor(inv[cids[start:end]],device=device)
        for name,v in (('families',pf),('metadata',pm),('permuted',pp)):output[name][start:end]=(v[row]*cf[ci]).sum(-1).cpu().numpy()
        bits=catalogue_fp[mid].float();soft=pb[row];inter=(soft*bits).sum(-1);output['fingerprint'][start:end]=(inter/(soft.sum(-1)+bits.sum(-1)-inter).clamp_min(1e-6)).cpu().numpy()
    # Permutation of candidate order must commute with pointwise scores.
    sample=np.arange(min(64,len(cids)));rev=sample[::-1].copy();mi=torch.tensor(inv[cids[rev]],device=device);qq=torch.tensor(qi[rev],device=device)
    np.testing.assert_allclose((pf[qq]*cf[mi]).sum(-1).cpu().numpy(),output['families'][rev],atol=1e-6,rtol=1e-6)
    assert all(np.isfinite(v).all() for v in output.values());output['family_confidence']=confidence.cpu().numpy()
    del hf,hm,hs,hb,q,qm,pf,pm,pb,cf,pp;torch.cuda.empty_cache();return output

def make_inputs():
    with np.load(INPUT/'arrays.npz') as z:external={k:z[k] for k in z.files}
    r6dir=ROOT/'r6_multiview_transfer_gpu/upload';panel=read(r6dir/'panel.json');qids=np.array([i for i,r in enumerate(panel) if r['split']!='train'],np.int64)
    with np.load(r6dir/'arrays.npz') as z:
        held={k:z[k][qids] for k in ('spectra','metadata','view_valid')};original_offsets=z['offsets'];original_cids=z['cand_ids'];fpbits=z['fp_bits']
    counts=np.diff(original_offsets)[qids];offsets=np.r_[0,np.cumsum(counts)];cids=np.concatenate([original_cids[original_offsets[i]:original_offsets[i+1]] for i in qids]);rows=[panel[i] for i in qids]
    return external,held,fpbits,qids,offsets,cids,rows

def real_data_preflight(device):
    with np.load(INPUT/'arrays.npz') as z:
        ids=z['fit'][:8];p=torch.tensor(z['spectra'][ids],device=device);m=torch.tensor(z['metadata'][ids],device=device);v=torch.tensor(z['view_valid'][ids],device=device)
        bits=torch.tensor(np.unpackbits(z['fp_bits'][ids],axis=1),device=device,dtype=torch.float32)
        y=torch.tensor(z['y'][ids],device=device);mask=torch.tensor(z['mask'][ids],device=device);g=z['group_ids']
    r6=load_module('r13_preflight_r6',ROOT/'r8_physical_evidence_gpu/upload/r6_frozen.py');model=r6.Model('late').to(device)
    ck=torch.load(ROOT/'r6_multiview_transfer_gpu/remote_output/model_late_8601.pt',map_location=device,weights_only=True);model.load_state_dict(ck['state_dict']);model.eval();del ck
    # Make last view masked, then alter it radically; valid measurements must not change.
    v=v.clone();v[:,-1]=False
    with torch.no_grad():
        q,_=model.spectrum(p,m,v);q2,_=model.spectrum(p.flip(1),m.flip(1),v.flip(1));torch.testing.assert_close(q,q2,atol=2e-5,rtol=2e-5)
        pp=p.clone();mm=m.clone();pp[:,-1]=1.;mm[:,-1]=1.;q3,_=model.spectrum(pp,mm,v);torch.testing.assert_close(q,q3,atol=2e-5,rtol=2e-5)
        x=torch.cat([F.normalize(q.float(),dim=-1),(m*v[:,:,None]).sum(1)/v.sum(1)[:,None]],1)
    groups=[torch.tensor(np.flatnonzero(g==i),device=device) for i in np.unique(g)];losses={}
    del model;torch.cuda.empty_cache()
    for name in HEADS:
        xx=bits if name=='structure' else x.clone()
        if name=='metadata':xx[:,:384]=0
        yy=bits if name=='fingerprint' else y;mm=None if name=='fingerprint' else mask
        head=Classifier(xx.shape[1],yy.shape[1]).to(device);opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
        losses[name]=train_step(head,opt,xx,yy,mm,groups);del head,opt
    torch.cuda.empty_cache();save('real_data_preflight.json',dict(status='PASS',queries=8,labels=len(g),losses=losses,view_order_invariant=True,masked_view_invariant=True))
    log('REAL DATA GPU PREFLIGHT PASS '+json.dumps(losses))

def main():
    import msvcrt,platform,sys
    parser=argparse.ArgumentParser();parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args();OUT.mkdir(exist_ok=True)
    lock=(HERE/'run.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    assert not (OUT/'metrics.json').exists(),'Completed R13; refuse duplicate'
    manifest=verified();torch.set_num_threads(1);torch.set_num_interop_threads(1);assert torch.cuda.is_available();torch.cuda.set_device(0);device=torch.device('cuda',0)
    torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/torch.cuda.get_device_properties(0).total_memory),0);preflight(device)
    # Full pipeline helper checks, independent of training data or outputs.
    fusion_preflight();real_data_preflight(device)
    if args.preflight_only:return
    deadline=time.time()+10800;save('run_identity.json',dict(kernel_sha256=sha(__file__),pid=os.getpid(),gpu=torch.cuda.get_device_name(0),torch=torch.__version__,numpy=np.__version__,
        python=sys.executable,platform=platform.platform(),cpu_affinity_mask=1,cpu_threads=1,gpu_allocator_cap_gib=6,started_unix=time.time(),deadline_unix=deadline))
    external,held,fpbits,qids,offsets,cids,rows=make_inputs();np.savez_compressed(OUT/'ranking_layout.npz',qids=qids,offsets=offsets,cids=cids)
    r11=load_module('frozen_r11',ROOT/'r11_physical_controls_local_gpu/kernel.py');r6=r11.dependency(ROOT/'r8_physical_evidence_gpu/upload')
    fit=torch.tensor(external['fit'],device=device);val=torch.tensor(external['validation'],device=device)
    fp=torch.tensor(np.unpackbits(external['fp_bits'],axis=1),device=device,dtype=torch.float32);y=torch.tensor(external['y'],device=device);mask=torch.tensor(external['mask'],device=device)
    group_ids=external['group_ids'];groups=[torch.tensor(np.flatnonzero(group_ids==g),device=device) for g in np.unique(group_ids)]
    prior=((y[fit]*mask[fit]).sum(0)/mask[fit].sum(0).clamp_min(1)).cpu().numpy();save('prior.json',dict(prior=prior.tolist(),group_ids=group_ids.tolist(),computed_from='external family_train only'))
    cache=HERE/'cache';cache.mkdir(exist_ok=True)
    for seed in SEEDS:
        stage('ENCODING',seed=seed);xe=encode_views(r6,seed,external,device,deadline,'external');xh=encode_views(r6,seed,held,device,deadline,'heldout');np.save(cache/f'held_{seed}.npy',xh)
        x=torch.tensor(xe,device=device)
        if seed==SEEDS[0]:benchmark(x,fp,y,mask,groups,fit,val,device,deadline)
        for name in HEADS:
            stage('TRAINING',seed=seed,head=name)
            xx=fp if name=='structure' else x.clone() if name=='metadata' else x
            if name=='metadata':xx[:,:384]=0
            fit_head(name,seed,xx,fp if name=='fingerprint' else y,None if name=='fingerprint' else mask,groups,fit,val,deadline)
        del x,xe,xh;torch.cuda.empty_cache()
    models={f'model_{h}_{s}.pt':sha(OUT/f'model_{h}_{s}.pt') for s in SEEDS for h in HEADS};save('training_complete.json',dict(models=12,hashes=models,updated_unix=time.time()))
    del fp,y,mask;torch.cuda.empty_cache();catalogue_fp=torch.tensor(np.unpackbits(fpbits,axis=1),device=device,dtype=torch.float16);del fpbits
    is_cal=np.array([r['split']=='validation' for r in rows]);base_meta=(held['metadata']*held['view_valid'][:,:,None]).sum(1)/held['view_valid'].sum(1)[:,None];perm=permutation(base_meta,is_cal)
    for seed in SEEDS:
        guard(deadline);stage('SCORING',seed=seed);base=baseline(r11,seed,qids,device);aux=score_aux(seed,np.load(cache/f'held_{seed}.npy'),catalogue_fp,cids,offsets,prior,group_ids,perm,device,deadline)
        np.savez_compressed(OUT/f'scores_{seed}.npz',base=base,**aux)
    del catalogue_fp;torch.cuda.empty_cache();stage('CALIBRATING');calibrate(rows,qids,offsets,r11)
    stage('EVALUATING_AND_AUDITING');evaluate(rows,qids,offsets,r11)
    save('completion.json',dict(status='COMPLETE_AUDITED',elapsed_seconds=time.monotonic()-START,peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
        peak_cuda_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,output_sha256={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.npz','.pt')},competition_submission=False))
    stage('COMPLETE_AUDITED')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(exist_ok=True);save('failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START));stage('FAILED',error=repr(exc));raise
