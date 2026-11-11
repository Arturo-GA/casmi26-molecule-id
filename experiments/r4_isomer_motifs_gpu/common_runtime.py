"""Bounded training and preflight shared by the two standalone notebooks."""
def preflight(data):
    checks=[];parameters={};indices=data.splits['train'][:2]
    for arm in ARMS:
        seed_all(SEEDS[0]);model=Model(arm).to(data.device);b=data.training_batch(indices,arm);model.eval()
        with torch.no_grad():
            scores,aux=model(b);assert torch.isfinite(scores).all()
            reverse=torch.arange(scores.shape[1]-1,-1,-1,device=data.device)
            changed=dict(b,inverse=b['inverse'][:,reverse],physical=b['physical'][:,reverse],valid=b['valid'][:,reverse])
            torch.testing.assert_close(model(changed)[0],scores[:,reverse],atol=1e-5,rtol=1e-4)
            torch.testing.assert_close(model.spectrum(b['spectra'],b['meta']),model.spectrum(b['spectra'].flip(2),b['meta']),atol=3e-5,rtol=3e-4)
            torch.testing.assert_close(model.spectrum(b['spectra'],b['meta']),model.spectrum(b['spectra'].flip(1),b['meta'].flip(1)),atol=3e-5,rtol=3e-4)
            extra_checks(data,model,b)
        model.train();opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
        opt.zero_grad(set_to_none=True);scores,aux=model(b);loss=training_loss(model,data,b,scores,aux)
        assert torch.isfinite(loss);loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();model.eval()
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},OUT/f'preflight_{arm}.pt')
        other=Model(arm).to(data.device);other.load_state_dict(torch.load(OUT/f'preflight_{arm}.pt',map_location=data.device,weights_only=True));other.eval()
        with torch.no_grad():torch.testing.assert_close(model(b)[0],other(b)[0])
        ranks,scores,neural=predict(model,data,indices)
        assert len(ranks)==2 and ((ranks>=1)&(ranks<=data.counts[indices])).all()
        assert len(scores)==int(data.counts[indices].sum()) and np.isfinite(neural).all()
        # Training and full-pool inference must use exactly the same scoring function.
        with torch.no_grad():sampled=model(b)[0][:,0].cpu().numpy()
        offset=np.r_[0,np.cumsum(data.counts[indices])[:-1]]
        np.testing.assert_allclose(sampled,scores[offset+data.truth[indices]],atol=.04 if data.device.type=='cuda' else 1e-4,rtol=.01 if data.device.type=='cuda' else 1e-4)
        parameters[arm]=sum(p.numel() for p in model.parameters());checks.append(arm+'_PASS')
        del model,other,opt,b
        if data.device.type=='cuda':torch.cuda.empty_cache()
    assert len(set(parameters.values()))==1,'Arms must have equal parameter counts'
    result=dict(status='PASS',device=str(data.device),checks=checks,parameters=parameters,
        invariants=['candidate_permutation','peak_permutation','view_permutation_with_metadata'],
        input_checks=['hashes','int64_target','formula_scaffold_isolation','finite_backward','checkpoint_roundtrip','full_pool_inference','training_inference_consistency'])
    save('preflight.json',result);log('PREFLIGHT '+json.dumps(result))

def train_step(model,opt,scaler,data,indices):
    model.train();b=data.training_batch(indices,model.variant);opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type='cuda',dtype=torch.float16):
        scores,aux=model(b);loss=training_loss(model,data,b,scores,aux)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
    scaler.scale(loss).backward();scaler.unscale_(opt)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
    scaler.step(opt);scaler.update();return float(loss.detach())

def benchmark(data):
    measurements={};worst=0.;ids=data.splits['train'][:BATCH]
    for arm in ARMS:
        seed_all(SEEDS[0]);model=Model(arm).to(data.device)
        opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);scaler=torch.amp.GradScaler('cuda',init_scale=128.)
        for _ in range(3):train_step(model,opt,scaler,data,ids)
        torch.cuda.synchronize();t=time.monotonic()
        for _ in range(6):train_step(model,opt,scaler,data,ids)
        torch.cuda.synchronize();step=(time.monotonic()-t)/6
        t=time.monotonic();predict(model,data,data.splits['validation']);torch.cuda.synchronize();validation=time.monotonic()-t
        estimate=1.3*(math.ceil(len(data.splits['train'])/BATCH)*step+validation)
        measurements[arm]=dict(step_seconds=step,validation_seconds=validation,conservative_epoch_seconds=estimate)
        worst=max(worst,estimate);del model,opt,scaler;torch.cuda.empty_cache()
    epochs=min(24,int((MAX_SECONDS-900-(time.monotonic()-START))/(len(ARMS)*len(SEEDS)*worst)))
    assert epochs>=4,f'Budget insufficient for all arms: {epochs} epochs'
    result=dict(measurements=measurements,max_epochs_per_model=epochs,models=len(ARMS)*len(SEEDS),
        estimated_training_seconds=epochs*len(SEEDS)*sum(x['conservative_epoch_seconds'] for x in measurements.values()),
        hard_timeout_seconds=MAX_SECONDS,batch=BATCH,early_stop_patience=4)
    save('resource_plan.json',result);log('RESOURCE PLAN '+json.dumps(result));return epochs

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input');parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args();OUT.mkdir(exist_ok=True,parents=True)
    if (OUT/'metrics.json').exists():raise RuntimeError('Completed output exists')
    if args.preflight_only:device=torch.device('cpu');torch.set_num_threads(1)
    else:
        if not torch.cuda.is_available():raise RuntimeError('GPU required; no CPU fallback')
        device=torch.device('cuda:0');torch.set_num_threads(2);log('GPU '+torch.cuda.get_device_name(0))
    path=Path(args.input) if args.input else next(p.parent for p in Path('/kaggle/input').rglob('input_manifest.json')
        if json.loads(p.read_text()).get('experiment')=='R3-GRAPH-RESIDUAL')
    data=Data(path,device);preflight(data)
    if args.preflight_only:return
    epochs=benchmark(data);selection=[]
    for seed in SEEDS:
        for arm in ARMS:
            selection.append(fit(data,arm,seed,epochs));save('selection.json',selection)
    evaluate(data,selection);diagnostics(data)

