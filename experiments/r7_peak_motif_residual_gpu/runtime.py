"""Build frozen representations once per seed, then train bounded paired heads."""
@torch.inference_mode()
def encode_spectrum_tokens(encoder,peaks,metadata,view_valid):
    device=peaks.device;b,v,p,_=peaks.shape;x=peaks.reshape(b*v,p,6)
    with torch.autocast(device_type=device.type,enabled=False):
        phase=x.float()[:,:,[0,4],None]*1000*encoder.frequencies*(2*math.pi)
        enriched=torch.cat([x.float(),phase.sin().flatten(2),phase.cos().flatten(2)],-1)
    with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
        condition=encoder.metadata(metadata.reshape(b*v,11))
        h=torch.cat([condition[:,None,:],encoder.peak(enriched)+condition[:,None,:]],1)
        padding=torch.cat([torch.zeros(b*v,1,device=device,dtype=torch.bool),x[:,:,2]<=0],1)
        for layer in encoder.layers:h=layer(h,src_key_padding_mask=padding)
        h=encoder.norm(h)
    cls=h[:,0].reshape(b,v,384)
    pooled=(cls*view_valid[:,:,None]).sum(1)/view_valid.sum(1).clamp_min(1)[:,None]
    q=F.normalize(pooled.float(),dim=-1)
    top=torch.topk(x[:,:,2],k=8,dim=1,sorted=True).indices
    selected=h.gather(1,(top+1)[:,:,None].expand(-1,-1,384))
    tokens=torch.cat([h[:,:1],selected],1).reshape(b,v,9,384)
    usable=torch.cat([torch.ones(b*v,1,device=device,dtype=torch.bool),x[:,:,2].gather(1,top)>0],1).reshape(b,v,9)&view_valid[:,:,None]
    return q,tokens.reshape(b,36,384),usable.reshape(b,36)

@torch.inference_mode()
def build_cache(config,seed,device,deadline):
    path=Path(config['cache'])/str(seed);path.mkdir(parents=True,exist_ok=True)
    if (path/'READY.json').exists():
        assert read(path/'READY.json')['kernel_sha256']==sha(__file__);return
    t=time.monotonic();r6=load_r6(config['r7']);data=r6.Data(config['r6'],device)
    manifest=read(Path(config['r7'])/'r7_manifest.json');weight_path=Path(config['weights'])/f'model_late_{seed}.pt'
    assert sha(weight_path)==manifest['weights'][weight_path.name]
    ck=torch.load(weight_path,map_location=device,weights_only=True)
    assert ck['kernel_sha256']==manifest['frozen_r6_kernel_sha256']
    seed_all(seed);model=r6.Model('late').to(device);model.load_state_dict(ck['state_dict']);model.eval();del ck
    n=len(data.panel);m=data.n_mol
    contexts=np.lib.format.open_memmap(path/'context.npy',mode='w+',dtype=np.float16,shape=(n,36,384))
    valid=np.lib.format.open_memmap(path/'context_valid.npy',mode='w+',dtype=bool,shape=(n,36))
    queries=np.lib.format.open_memmap(path/'query.npy',mode='w+',dtype=np.float32,shape=(n,384))
    molecules=torch.zeros(m,384,device=device,dtype=torch.float32)
    unique=np.unique(data.a['cand_ids'])
    for start in range(0,len(unique),96):
        if time.time()>deadline:raise RuntimeError('Budget reached during molecular cache')
        mids=unique[start:start+96]
        with torch.autocast(device_type='cuda',dtype=torch.float16):molecules[mids]=model.molecules(data.fp[mids].float(),data.graphs(mids))
        if start%49920==0:log(f'CACHE {seed} molecules {start}/{len(unique)}')
    np.save(path/'molecule.npy',molecules.cpu().numpy())
    encoder=model.spectrum
    for start in range(0,n,16):
        if time.time()>deadline:raise RuntimeError('Budget reached during spectrum cache')
        ids=np.arange(start,min(n,start+16));peaks,metadata,view_valid=data.views(ids)
        q,tokens,usable=encode_spectrum_tokens(encoder,peaks,metadata,view_valid)
        queries[ids]=q.cpu().numpy();contexts[ids]=tokens.cpu().numpy();valid[ids]=usable.cpu().numpy()
        if start%4000==0:log(f'CACHE {seed} spectra {start}/{n}')
    contexts.flush();valid.flush();queries.flush()
    base=np.lib.format.open_memmap(path/'base.npy',mode='w+',dtype=np.float32,shape=(len(data.a['cand_ids']),))
    qgpu=torch.tensor(np.array(queries),device=device);qid=np.repeat(np.arange(n),data.counts)
    for start in range(0,len(base),4096):
        qi=torch.tensor(qid[start:start+4096],device=device)
        mi=torch.tensor(data.a['cand_ids'][start:start+4096],device=device,dtype=torch.long)
        base[start:start+4096]=((qgpu[qi]*molecules[mi]).sum(-1)/.07).cpu().numpy()
    base.flush();assert np.isfinite(base).all()
    # Test cache against original inference on training queries only.
    checkids=data.splits['train'][:4];direct=r6.predict(model,data,checkids)['multi'][1]
    flat=np.concatenate([np.arange(data.offsets[i],data.offsets[i+1]) for i in checkids])
    error=float(np.max(np.abs(direct-base[flat])))
    assert error<.03,('Frozen cache differs from R6 inference',error)
    ready=dict(status='COMPLETE',seed=seed,kernel_sha256=sha(__file__),frozen_checkpoint_sha256=sha(weight_path),
        training_only_inference_max_abs_error=error,queries=n,molecules=m,elapsed_seconds=time.monotonic()-t)
    (path/'READY.json').write_text(json.dumps(ready,indent=2),encoding='utf-8');save(f'cache_audit_{seed}.json',ready)
    log('CACHE COMPLETE '+json.dumps(ready))
    del data,model,molecules,qgpu,contexts,valid,queries,base
    torch.cuda.empty_cache()

def snapshot(model,opt,rng,state,cache):
    return dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=copy.deepcopy(rng.bit_generator.state),
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(cache.device),state=copy.deepcopy(state),
        kernel_sha256=sha(__file__),seed=cache.seed)

def fit(cache,arm,epochs,deadline):
    seed=cache.seed;name=f'{arm}_{seed}';seed_all(seed+100);rng=np.random.default_rng(seed+100)
    model=Head().to(cache.device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    state=dict(epoch=1,cursor=0,order=None,steps=0,loss_sum=0.,loss_n=0,history=[],best=-1.,best_epoch=0,bad=0)
    last=OUT/f'last_{name}.pt'
    if last.exists():
        ck=torch.load(last,map_location=cache.device,weights_only=False)
        assert ck['kernel_sha256']==sha(__file__) and ck['seed']==seed
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);rng.bit_generator.state=ck['rng']
        torch.set_rng_state(ck['torch_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu(),cache.device);state=ck['state'];del ck
    def keep():checkpoint(last,snapshot(model,opt,rng,state,cache))
    while state['epoch']<=epochs:
        ep=state['epoch'];t=time.monotonic()
        if state['order'] is None:
            state['order']=rng.permutation(cache.train_ids);state['cursor']=0;state['loss_sum']=0.;state['loss_n']=0
        while state['cursor']<len(state['order']):
            if time.time()>deadline:keep();raise RuntimeError('Training deadline; incomplete comparison preserved')
            ids=state['order'][state['cursor']:state['cursor']+BATCH]
            # Constant LR makes early stopping/continuation interpretable across caps.
            try:loss,norm=step(model,opt,cache,ids,arm)
            except Exception as exc:
                checkpoint(OUT/f'failure_context_{name}.pt',dict(indices=ids,error=str(exc),checkpoint=snapshot(model,opt,rng,state,cache)))
                raise
            state['cursor']+=len(ids);state['steps']+=1;state['loss_sum']+=loss;state['loss_n']+=1
            if state['steps']%250==0:
                keep();log(f'TRAIN {name} epoch{ep} {state["cursor"]}/{len(state["order"])} loss{state["loss_sum"]/state["loss_n"]:.5f}')
        result=predict(model,cache,cache.splits['validation'],arm);metric=float(rr(result['ranks']).mean())
        if metric>state['best']+1e-12:
            state['best']=metric;state['best_epoch']=ep;state['bad']=0
            checkpoint(OUT/f'model_{name}.pt',dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                arm=arm,seed=seed,epoch=ep,kernel_sha256=sha(__file__)))
        else:state['bad']+=1
        row=dict(epoch=ep,loss=state['loss_sum']/state['loss_n'],validation_mrr25=metric,
            frozen_validation_mrr25=float(rr(result['baseline_ranks']).mean()),seconds=time.monotonic()-t)
        state['history'].append(row);save(f'history_{name}.json',state['history']);log('EPOCH '+name+' '+json.dumps(row))
        state['epoch']+=1;state['order']=None;state['cursor']=0;keep()
        if ep>=5 and state['bad']>=4:break
    selection=dict(arm=arm,seed=seed,best_epoch=state['best_epoch'],validation_mrr25=state['best'],epochs_run=len(state['history']),
        training_queries=len(cache.train_ids),finished_unix=time.time())
    save(f'selection_{name}.json',selection);del model,opt;torch.cuda.empty_cache()

def probe(config,deadline,workers):
    torch.set_num_threads(2);torch.cuda.set_device(0);device=torch.device('cuda',0)
    preflight(device);build_cache(config,SEEDS[0],device,deadline);cache=Cache(config,SEEDS[0],device)
    measured={}
    for arm in ARMS:
        seed_all(8700);model=Head().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        ids=cache.train_ids[:BATCH]
        for _ in range(2):step(model,opt,cache,ids,arm)
        torch.cuda.synchronize();t=time.monotonic()
        for _ in range(6):step(model,opt,cache,ids,arm)
        torch.cuda.synchronize();seconds=(time.monotonic()-t)/6
        t=time.monotonic();predict(model,cache,cache.splits['validation'],arm);torch.cuda.synchronize();validation=time.monotonic()-t
        measured[arm]=dict(step_seconds=seconds,validation_seconds=validation,
            epoch_seconds=1.35*(math.ceil(len(cache.train_ids)/BATCH)*seconds+validation))
        del model,opt;torch.cuda.empty_cache()
    worst=max(v['epoch_seconds'] for v in measured.values());waves=math.ceil(len(SEEDS)/workers)
    cache_time=read(OUT/f'cache_audit_{SEEDS[0]}.json')['elapsed_seconds']
    epochs=min(16,int((deadline-time.time()-900-waves*cache_time)/(waves*len(ARMS)*worst)))
    assert epochs>=3,('Insufficient useful matched training within budget',epochs)
    result=dict(status='PASS',workers=workers,measurements=measured,max_epochs=epochs,models=6,
        estimated_upper_remaining_seconds=waves*(len(ARMS)*epochs*worst+cache_time)+300,
        hard_timeout_seconds=21600,deadline_unix=deadline)
    save('resource_plan.json',result);log('RESOURCE PLAN '+json.dumps(result))

def training_worker(config,gpu,tasks,epochs,deadline):
    torch.set_num_threads(2);torch.cuda.set_device(gpu);device=torch.device('cuda',gpu)
    while True:
        seed=tasks.get()
        if seed is None:return
        try:
            build_cache(config,seed,device,deadline);cache=Cache(config,seed,device)
            for arm in ARMS:fit(cache,arm,epochs,deadline)
            del cache;torch.cuda.empty_cache()
        except Exception as exc:
            save(f'failure_seed_{seed}.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise

def evaluation_worker(config,gpu,seeds):
    torch.set_num_threads(2);torch.cuda.set_device(gpu);device=torch.device('cuda',gpu)
    for seed in seeds:
        cache=Cache(config,seed,device)
        ids=np.array([i for i,r in enumerate(cache.panel) if r['split'] not in ('train','validation')],np.int64)
        for arm in ARMS:
            model=Head().to(device);ck=torch.load(OUT/f'model_{arm}_{seed}.pt',map_location=device,weights_only=True)
            assert ck['kernel_sha256']==sha(__file__);model.load_state_dict(ck['state_dict'])
            result=predict(model,cache,ids,arm);np.savez_compressed(OUT/f'evaluation_{arm}_{seed}.npz',**result)
            log('EVALUATED '+arm+' '+str(seed));del model,ck
        del cache;torch.cuda.empty_cache()
