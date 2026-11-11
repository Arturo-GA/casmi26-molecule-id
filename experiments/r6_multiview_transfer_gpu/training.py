"""Resumable bounded training, independent GPU workers and numeric preflight."""
def rng_snapshot(rng,device):
    return dict(python=random.getstate(),numpy=np.random.get_state(),generator=copy.deepcopy(rng.bit_generator.state),
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)
def rng_restore(snapshot,rng,device):
    random.setstate(snapshot['python']);np.random.set_state(snapshot['numpy']);rng.bit_generator.state=snapshot['generator']
    torch.set_rng_state(snapshot['torch'].cpu())
    if device.type=='cuda':torch.cuda.set_rng_state(snapshot['cuda'].cpu(),device)

def state_bundle(model,opt,scaler,rng,device,progress):
    return dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                rng=rng_snapshot(rng,device),progress=copy.deepcopy(progress),arm=model.arm,
                consecutive_amp_overflows=getattr(model,'_consecutive_amp_overflows',0),kernel_sha256=sha(__file__))
def restore_bundle(checkpoint,model,opt,scaler,rng,device):
    assert checkpoint['kernel_sha256']==sha(__file__),'Resume requires identical code'
    model.load_state_dict(checkpoint['state_dict']);opt.load_state_dict(checkpoint['optimizer']);scaler.load_state_dict(checkpoint['scaler'])
    model._consecutive_amp_overflows=checkpoint['consecutive_amp_overflows'];rng_restore(checkpoint['rng'],rng,device)
    return checkpoint['progress']

def take_step(model,opt,scaler,data,ids,rng):
    model.train();opt.zero_grad(set_to_none=True);b=data.training_batch(ids,rng)
    with torch.autocast(device_type=data.device.type,dtype=torch.float16,enabled=data.device.type=='cuda'):
        out=model(b);loss=objective(model,data,b,out)
    update=optimizer_step(loss,model,opt,scaler)
    return float(loss.detach()),update

def preflight(data):
    report={};ids=data.splits['train'][:2]
    for arm in ARMS:
        seed_all(8600);rng=np.random.default_rng(8600);model=Model(arm).to(data.device);b=data.training_batch(ids,rng);model.eval()
        with torch.no_grad():
            original=model(b);assert torch.isfinite(original['local']).all()
            reverse=torch.arange(b['inverse'].shape[1]-1,-1,-1,device=data.device)
            changed=dict(b,inverse=b['inverse'][:,reverse],valid=b['valid'][:,reverse])
            torch.testing.assert_close(model(changed)['local'],original['local'][:,reverse],atol=3e-5,rtol=3e-4)
            torch.testing.assert_close(model(dict(b,peaks=b['peaks'].flip(2)))['local'],original['local'],atol=3e-5,rtol=3e-4)
            torch.testing.assert_close(model(dict(b,peaks=b['peaks'].flip(1),meta=b['meta'].flip(1),views=b['views'].flip(1)))['local'],original['local'],atol=3e-5,rtol=3e-4)
            # Adding an absent view must not change output; no all-masked attention NaNs.
            padded=dict(b,peaks=F.pad(b['peaks'],(0,0,0,0,0,1)),meta=F.pad(b['meta'],(0,0,0,1)),views=F.pad(b['views'],(0,1),value=False))
            torch.testing.assert_close(model(padded)['local'],original['local'],atol=5e-5,rtol=5e-4)
        opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
        scaler=torch.amp.GradScaler(data.device.type,enabled=data.device.type=='cuda',init_scale=128.)
        loss,step=take_step(model,opt,scaler,data,ids,rng);assert step['updated']
        checkpoint_save(OUT/f'preflight_{arm}.pt',state_bundle(model,opt,scaler,rng,data.device,dict(epoch=1,cursor=2)))
        # The exact next stochastic optimizer step can be reproduced from the saved full state.
        next_loss,_=take_step(model,opt,scaler,data,ids,rng);expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        other=Model(arm).to(data.device);other_opt=torch.optim.AdamW(other.parameters(),lr=.0003,weight_decay=.01)
        other_scaler=torch.amp.GradScaler(data.device.type,enabled=data.device.type=='cuda',init_scale=128.);other_rng=np.random.default_rng(1)
        ck=torch.load(OUT/f'preflight_{arm}.pt',map_location=data.device,weights_only=False)
        restore_bundle(ck,other,other_opt,other_scaler,other_rng,data.device);repeated_loss,_=take_step(other,other_opt,other_scaler,data,ids,other_rng)
        tolerance=3e-3 if data.device.type=='cuda' else 2e-6
        assert abs(next_loss-repeated_loss)<tolerance,(arm,next_loss,repeated_loss)
        for k,v in other.state_dict().items():torch.testing.assert_close(v.cpu(),expected[k],atol=tolerance,rtol=tolerance)
        model.eval();result=predict(model,data,ids,include_single=True)
        assert all(len(x[0])==len(ids) for x in result.values())
        p,m,v=data.views(ids,single=True)
        with torch.no_grad():direct=model(dict(b,peaks=p,meta=m,views=v))['local'][:,0].cpu().numpy()
        starts=np.r_[0,np.cumsum(data.counts[ids])[:-1]]
        np.testing.assert_allclose(direct,result['single'][1][starts+data.truth[ids]],
            atol=.025 if data.device.type=='cuda' else 2e-5,rtol=.01 if data.device.type=='cuda' else 2e-5)
        report[arm]=dict(status='PASS',parameters=sum(p.numel() for p in model.parameters()),first_loss=loss,
            resume_next_loss_delta=abs(next_loss-repeated_loss),full_mass_candidate_scores=len(result['multi'][1]))
        del model,other,opt,other_opt,scaler,other_scaler,ck,b,expected
        (OUT/f'preflight_{arm}.pt').unlink()
        if data.device.type=='cuda':torch.cuda.empty_cache()
    assert len({r['parameters'] for r in report.values()})==1
    save('preflight_'+str(data.device).replace(':','_')+'.json',dict(status='PASS',arms=report,
        invariants=['candidate','peak','view','absent_view_padding','training_inference_scores'],resume='optimizer_scaler_rng_next_step',input_sha256=sha(data.path/'input_manifest.json')))
    log('PREFLIGHT '+str(data.device)+' '+json.dumps(report))

def benchmark_worker(path,out_dir,gpu,workers,deadline):
    global OUT
    OUT=Path(out_dir);torch.set_num_threads(2);torch.cuda.set_device(gpu);device=torch.device('cuda',gpu)
    data=Data(path,device);preflight(data);measurements={}
    for arm in ARMS:
        seed_all(8600);rng=np.random.default_rng(8600);model=Model(arm).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);scaler=torch.amp.GradScaler('cuda',init_scale=128.)
        ids=data.splits['train'][:BATCH]
        for _ in range(2):take_step(model,opt,scaler,data,ids,rng)
        torch.cuda.synchronize(device);t=time.monotonic()
        for _ in range(6):take_step(model,opt,scaler,data,ids,rng)
        torch.cuda.synchronize(device);seconds=(time.monotonic()-t)/6
        t=time.monotonic();predict(model,data,data.splits['validation']);torch.cuda.synchronize(device)
        validation=time.monotonic()-t
        estimate=1.35*(math.ceil(len(data.splits['train'])/BATCH)*seconds+validation)
        measurements[arm]=dict(step_seconds=seconds,validation_seconds=validation,epoch_seconds=estimate)
        del model,opt,scaler;torch.cuda.empty_cache()
    worst=max(v['epoch_seconds'] for v in measurements.values());jobs_per_worker=math.ceil(len(ARMS)*len(SEEDS)/workers)
    epochs=min(30,int((deadline-time.time()-900)/(worst*jobs_per_worker)))
    assert epochs>=4,('Too little time for matched comparison',epochs)
    result=dict(status='PASS',gpu=torch.cuda.get_device_name(gpu),workers=workers,measurements=measurements,
        max_epochs_per_model=epochs,models=len(ARMS)*len(SEEDS),estimated_upper_training_seconds=epochs*jobs_per_worker*worst,
        deadline_utc_seconds=deadline,hard_timeout_seconds=36000)
    save('resource_plan.json',result);log('RESOURCE PLAN '+json.dumps(result))

def fit(data,arm,seed,epochs,deadline):
    name=f'{arm}_{seed}';seed_all(seed);rng=np.random.default_rng(seed);model=Model(arm).to(data.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);scaler=torch.amp.GradScaler('cuda',init_scale=128.)
    state=dict(epoch=1,cursor=0,order=None,best=-1.,best_epoch=0,bad=0,steps=0,history=[],loss_sum=0.,loss_count=0,overflows=0)
    last=OUT/f'last_{name}.pt';steps_per_epoch=math.ceil(len(data.splits['train'])/BATCH);maximum_steps=epochs*steps_per_epoch
    if last.exists():
        ck=torch.load(last,map_location=data.device,weights_only=False);state=restore_bundle(ck,model,opt,scaler,rng,data.device);del ck
        log('RESUME '+name+f" epoch{state['epoch']} cursor{state['cursor']}")
    def snapshot():checkpoint_save(last,state_bundle(model,opt,scaler,rng,data.device,state))
    while state['epoch']<=epochs:
        ep=state['epoch'];t=time.monotonic()
        if state['order'] is None:state['order']=rng.permutation(data.splits['train']);state['cursor']=0;state['loss_sum']=0.;state['loss_count']=0
        while state['cursor']<len(state['order']):
            if time.time()>deadline:snapshot();raise RuntimeError('Wall-time training budget reached; checkpoint preserved, comparison incomplete')
            ids=state['order'][state['cursor']:state['cursor']+BATCH]
            progress=state['steps']/max(1,maximum_steps);warmup=.05
            factor=max(1e-3,progress/warmup) if progress<warmup else .1+.9*.5*(1+math.cos(math.pi*min(1.,(progress-warmup)/(1-warmup))))
            for group in opt.param_groups:group['lr']=.0003*factor
            rng_before=rng_snapshot(rng,data.device)
            try:loss,step=take_step(model,opt,scaler,data,ids,rng)
            except Exception as exc:
                checkpoint_save(OUT/f'failure_context_{name}.pt',dict(indices=ids,rng_before=rng_before,
                    scale=scaler.get_scale(),error=str(exc),state=state_bundle(model,opt,scaler,rng,data.device,state)))
                raise
            state['steps']+=1;state['cursor']+=len(ids);state['loss_sum']+=loss;state['loss_count']+=1
            if not step['updated']:
                state['overflows']+=1;log('AMP_BACKOFF '+name+' '+json.dumps(step))
                save(f'overflows_{name}.json',dict(total=state['overflows'],last_step=state['steps'],last=step))
            if state['steps']%250==0:log(f"GPU{data.device.index} {name} epoch{ep} {state['cursor']}/{len(state['order'])} loss{state['loss_sum']/state['loss_count']:.4f}")
            if state['steps']%500==0:snapshot()
        ranks,_=predict(model,data,data.splits['validation'])['multi'];metric=float(rr(ranks).mean())
        if metric>state['best']+1e-12:
            state['best']=metric;state['best_epoch']=ep;state['bad']=0
            checkpoint_save(OUT/f'model_{name}.pt',dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},arm=arm,seed=seed,best_epoch=ep,kernel_sha256=sha(__file__)))
        else:state['bad']+=1
        row=dict(epoch=ep,loss=state['loss_sum']/state['loss_count'],validation_mrr25=metric,seconds=time.monotonic()-t,amp_scale=scaler.get_scale(),overflows=state['overflows'])
        state['history'].append(row);save(f'history_{name}.json',state['history']);log('EPOCH '+name+' '+json.dumps(row))
        state['epoch']+=1;state['order']=None;state['cursor']=0;snapshot()
        save(f'progress_{name}.json',dict(stage='TRAINING',epoch=ep,max_epochs=epochs,gpu=data.device.index,updated_unix=time.time()))
        if ep>=6 and state['bad']>=5:break
    selection=dict(arm=arm,seed=seed,best_epoch=state['best_epoch'],validation_mrr25=state['best'],epochs_run=len(state['history']),overflows=state['overflows'])
    save(f'selection_{name}.json',selection);save(f'progress_{name}.json',dict(stage='TRAINING_COMPLETE',gpu=data.device.index,updated_unix=time.time()))
    del model,opt,scaler;torch.cuda.empty_cache();return selection

def training_worker(path,out_dir,gpu,tasks,epochs,deadline):
    global OUT
    OUT=Path(out_dir);torch.set_num_threads(2);torch.cuda.set_device(gpu);data=Data(path,torch.device('cuda',gpu))
    while True:
        task=tasks.get()
        if task is None:return
        arm,seed=task
        try:fit(data,arm,seed,epochs,deadline)
        except Exception as exc:
            save(f'failure_{arm}_{seed}.json',dict(status='ERROR',error=repr(exc),traceback=traceback.format_exc(),gpu=gpu,updated_unix=time.time()))
            log('TRAINING FAILED '+arm+' '+str(seed)+' '+repr(exc));raise

def evaluation_worker(path,out_dir,gpu,jobs):
    global OUT
    OUT=Path(out_dir);torch.set_num_threads(2);torch.cuda.set_device(gpu);data=Data(path,torch.device('cuda',gpu))
    ids=np.concatenate([v for s,v in data.splits.items() if s not in ('train','validation')]);ids.sort()
    for arm,seed in jobs:
        model=Model(arm).to(data.device);ck=torch.load(OUT/f'model_{arm}_{seed}.pt',map_location=data.device,weights_only=True);model.load_state_dict(ck['state_dict'])
        result=predict(model,data,ids,include_single=True)
        np.savez_compressed(OUT/f'evaluation_{arm}_{seed}.npz',ids=ids,multi_ranks=result['multi'][0],multi_scores=result['multi'][1],single_ranks=result['single'][0],single_scores=result['single'][1])
        log('EVALUATED '+arm+' '+str(seed));del model,ck;torch.cuda.empty_cache()
