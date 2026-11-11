def fit(env,arm,epochs,deadline):
    name=f'{arm}_{env.seed}';seed_all(env.seed+300);rng=np.random.default_rng(env.seed+300)
    aug=torch.Generator(device=env.device).manual_seed(env.seed+10300)
    model=Adapter(env).to(env.device);opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
    scaler=torch.amp.GradScaler(env.device.type,enabled=env.device.type=='cuda',init_scale=128.)
    initial=predict(model,env,env.data.splits['validation']);initial_mrr=float(rr(initial['ranks']).mean())
    state=dict(epoch=1,cursor=0,order=None,steps=0,loss_sum=0.,loss_n=0,best=initial_mrr,best_epoch=0,bad=0,overflows=0,
        history=[dict(epoch=0,validation_mrr25=initial_mrr,seconds=0.,overflows=0)])
    best=OUT/f'model_{name}.pt';last=OUT/f'last_{name}.pt'
    if last.exists():
        ck=torch.load(last,map_location=env.device,weights_only=False);state=restore(ck,model,opt,scaler,env,rng,aug);del ck
    else:checkpoint(best,dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},arm=arm,seed=env.seed,epoch=0,kernel_sha256=sha(__file__)))
    def keep():checkpoint(last,bundle(model,opt,scaler,env,rng,aug,state))
    while state['epoch']<=epochs:
        ep=state['epoch'];t=time.monotonic()
        if state['order'] is None:
            state['order']=rng.permutation(env.data.splits['train']);state['cursor']=0;state['loss_sum']=0.;state['loss_n']=0
        while state['cursor']<len(state['order']):
            if time.time()>deadline:keep();raise RuntimeError('Training deadline reached; complete state retained')
            ids=state['order'][state['cursor']:state['cursor']+BATCH]
            try:loss,update=take_step(model,opt,scaler,env,ids,rng,arm,aug)
            except Exception as exc:
                checkpoint(OUT/f'failure_context_{name}.pt',dict(indices=ids,error=str(exc),state=bundle(model,opt,scaler,env,rng,aug,state)));raise
            state['cursor']+=len(ids);state['steps']+=1;state['loss_sum']+=loss;state['loss_n']+=1
            if not update['updated']:
                state['overflows']+=1;log('AMP_BACKOFF '+name+' '+json.dumps(update))
            if state['steps']%250==0:log(f'TRAIN GPU{env.device.index} {name} epoch{ep} {state["cursor"]}/{len(state["order"])} loss{state["loss_sum"]/state["loss_n"]:.5f}')
            if state['steps']%500==0:keep()
        result=predict(model,env,env.data.splits['validation']);metric=float(rr(result['ranks']).mean())
        if metric>state['best']+1e-12:
            state['best']=metric;state['best_epoch']=ep;state['bad']=0
            checkpoint(best,dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},arm=arm,seed=env.seed,epoch=ep,kernel_sha256=sha(__file__)))
        else:state['bad']+=1
        row=dict(epoch=ep,loss=state['loss_sum']/state['loss_n'],validation_mrr25=metric,seconds=time.monotonic()-t,overflows=state['overflows'])
        state['history'].append(row);save(f'history_{name}.json',state['history']);log('EPOCH '+name+' '+json.dumps(row))
        state['epoch']+=1;state['order']=None;state['cursor']=0;keep()
        if ep>=4 and state['bad']>=3:break
    save(f'selection_{name}.json',dict(arm=arm,seed=env.seed,best_epoch=state['best_epoch'],validation_mrr25=state['best'],
        epochs_run=len(state['history'])-1,overflows=state['overflows'],finished_unix=time.time()))
    del model,opt,scaler;torch.cuda.empty_cache()

def probe(config,deadline,workers):
    torch.set_num_threads(2);torch.cuda.set_device(0);device=torch.device('cuda',0);preflight(config,device)
    start=time.monotonic();env=Env(config,8601,device);setup=time.monotonic()-start;measurements={}
    for arm in ARMS:
        seed_all(8800);rng=np.random.default_rng(8800);aug=torch.Generator(device=device).manual_seed(18800)
        model=Adapter(env).to(device);opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01);scaler=torch.amp.GradScaler('cuda',init_scale=128.)
        ids=env.data.splits['train'][:BATCH]
        for _ in range(2):take_step(model,opt,scaler,env,ids,rng,arm,aug)
        torch.cuda.synchronize();t=time.monotonic()
        for _ in range(6):take_step(model,opt,scaler,env,ids,rng,arm,aug)
        torch.cuda.synchronize();step_seconds=(time.monotonic()-t)/6
        t=time.monotonic();predict(model,env,env.data.splits['validation']);torch.cuda.synchronize();validation=time.monotonic()-t
        measurements[arm]=dict(step_seconds=step_seconds,validation_seconds=validation,
            epoch_seconds=1.35*(math.ceil(len(env.data.splits['train'])/BATCH)*step_seconds+validation))
        del model,opt,scaler;torch.cuda.empty_cache()
    waves=math.ceil(len(SEEDS)/workers);worst=max(x['epoch_seconds'] for x in measurements.values())
    epochs=min(8,int((deadline-time.time()-900-waves*setup)/(waves*len(ARMS)*worst)))
    assert epochs>=3,('Not enough matched training time',epochs)
    plan=dict(status='PASS',workers=workers,models=9,max_epochs=epochs,measurements=measurements,
        estimated_upper_remaining_seconds=waves*(len(ARMS)*epochs*worst+setup)+300,deadline_unix=deadline,hard_timeout_seconds=14400)
    save('resource_plan.json',plan);log('RESOURCE PLAN '+json.dumps(plan))

def worker(config,gpu,tasks,epochs,deadline):
    torch.set_num_threads(2);torch.cuda.set_device(gpu);device=torch.device('cuda',gpu)
    while True:
        seed=tasks.get()
        if seed is None:return
        try:
            env=Env(config,seed,device)
            for arm in ARMS:fit(env,arm,epochs,deadline)
            del env;torch.cuda.empty_cache()
        except Exception as exc:
            save(f'failure_seed_{seed}.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise

def evaluator(config,gpu,seeds):
    torch.set_num_threads(2);torch.cuda.set_device(gpu);device=torch.device('cuda',gpu)
    for seed in seeds:
        env=Env(config,seed,device);ids=np.array([i for i,r in enumerate(env.data.panel) if r['split'] not in ('train','validation')])
        for arm in ('frozen',)+ARMS:
            model=Adapter(env).to(device)
            if arm!='frozen':
                ck=torch.load(OUT/f'model_{arm}_{seed}.pt',map_location=device,weights_only=True)
                assert ck['kernel_sha256']==sha(__file__);model.load_state_dict(ck['state_dict']);del ck
            for mode,stress in [('clean',False),('stress',True)]:
                result=predict(model,env,ids,stress=stress);np.savez_compressed(OUT/f'evaluation_{arm}_{seed}_{mode}.npz',**result)
            del model;torch.cuda.empty_cache();log('EVALUATED '+arm+' '+str(seed))
        del env;torch.cuda.empty_cache()

def aggregate(config):
    panel=read(Path(config['data'])/'panel.json');ids=None;values={mode:{} for mode in ('clean','stress')};ranks={mode:{} for mode in values}
    for mode in values:
        for arm in ('frozen',)+ARMS:
            matrices=[]
            for seed in SEEDS:
                with np.load(OUT/f'evaluation_{arm}_{seed}_{mode}.npz') as a:
                    if ids is None:ids=a['ids'].copy()
                    else:np.testing.assert_array_equal(ids,a['ids'])
                    matrices.append(a['ranks'])
            ranks[mode][arm]=np.stack(matrices);values[mode][arm]=rr(ranks[mode][arm])
    rows=[panel[i] for i in ids];source=np.array([r['source'] for r in rows]);enveda=source=='enveda-180'
    masks=dict(enveda=enveda,ood=~enveda)
    for src in sorted(set(source)):masks['source_'+src]=source==src
    panels={}
    for mode in values:
        for name,mask in masks.items():
            selected=[r for r,k in zip(rows,mask) if k];comparisons={}
            for arm,base in [('quality_views','clean'),('quality','clean'),('quality_views','quality'),('quality_views','frozen'),('clean','frozen')]:
                comparisons[arm+'_minus_'+base]=paired_interval(values[mode][arm][:,mask]-values[mode][base][:,mask],selected,equal_source=name=='ood')
            arms={a:dict(mrr25=float(v[:,mask].mean()),per_seed=v[:,mask].mean(1).tolist(),top1=float((ranks[mode][a][:,mask]==1).mean()),recall25=float((ranks[mode][a][:,mask]<=25).mean())) for a,v in values[mode].items()}
            panels[mode+'/'+name]=dict(n=int(mask.sum()),arms=arms,comparisons=comparisons)
    primary=panels['clean/ood']['comparisons']['quality_views_minus_clean']
    gate=dict(primary_ci_positive=primary['ci95'][0]>0,three_seeds_positive=all(v>0 for v in primary['per_seed_delta']),
        two_sources_positive=sum(v>0 for v in primary['per_source_delta'].values())>=2,
        enveda_nondegrading=panels['clean/enveda']['comparisons']['quality_views_minus_clean']['delta_mrr25']>=0,
        exceeds_frozen_ood=panels['clean/ood']['comparisons']['quality_views_minus_frozen']['delta_mrr25']>0)
    gate['prioritize_for_fresh_confirmation']=all(gate.values())
    result=dict(status='COMPLETE',experiment='R9-ACQUISITION-ROBUSTNESS',primary=primary,gate=gate,panels=panels,
        selection=[read(OUT/f'selection_{a}_{s}.json') for a in ARMS for s in SEEDS],kernel_sha256=sha(__file__),
        r6_input_manifest_sha256=sha(Path(config['data'])/'input_manifest.json'),exploratory_reused_test=True,
        independent_confirmation=False,oracle_formula=False,competition_submission=False,elapsed_seconds=time.monotonic()-START)
    save('metrics.json',result);save('evaluation_ids.json',rows);log('COMPLETE '+json.dumps(dict(primary=primary,gate=gate)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--preflight-only',action='store_true');p.add_argument('--data');p.add_argument('--dependency');p.add_argument('--weights');p.add_argument('--cpu',action='store_true');args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.preflight_only:
        torch.set_num_threads(1);device=torch.device('cpu' if args.cpu else 'cuda');config=dict(data=args.data,dependency=args.dependency,weights=args.weights,cache=str(OUT/'cache'))
        preflight(config,device);return
    assert torch.cuda.is_available(),'GPU required'
    assert not (OUT/'metrics.json').exists(),'Already complete'
    root=Path('/kaggle/input');dep=next(p.parent for p in root.rglob('r7_manifest.json') if read(p).get('experiment')=='R7-PEAK-MOTIF-RESIDUAL')
    manifest=read(dep/'r7_manifest.json');data=next(p.parent for p in root.rglob('input_manifest.json') if sha(p)==manifest['r6_input_manifest_sha256'])
    assert sha(dep/'r6_frozen.py')==manifest['frozen_r6_kernel_sha256']
    weights=next(p.parent for p in root.rglob('model_late_8601.pt') if sha(p)==manifest['weights']['model_late_8601.pt'])
    for name,h in manifest['weights'].items():assert sha(weights/name)==h
    config=dict(data=str(data),dependency=str(dep),weights=str(weights),cache='/kaggle/temp/r9_molecular_cache')
    deadline=time.time()+12600;workers=min(2,torch.cuda.device_count())
    save('run_identity.json',dict(kernel_sha256=sha(__file__),started_unix=time.time(),deadline_unix=deadline,workers=workers,
        gpus=[torch.cuda.get_device_name(i) for i in range(workers)],config=config,torch_version=torch.__version__))
    ctx=multiprocessing.get_context('spawn');probe_process=ctx.Process(target=probe,args=(config,deadline,workers));probe_process.start();probe_process.join()
    if probe_process.exitcode:raise RuntimeError('Preflight/benchmark failed; no full training')
    epochs=read(OUT/'resource_plan.json')['max_epochs'];tasks=ctx.Queue()
    for seed in SEEDS:tasks.put(seed)
    for _ in range(workers):tasks.put(None)
    jobs=[ctx.Process(target=worker,args=(config,i,tasks,epochs,deadline)) for i in range(workers)]
    for job in jobs:job.start()
    while any(j.is_alive() for j in jobs):
        if any(j.exitcode not in (None,0) for j in jobs) or time.time()>deadline+30:
            for j in jobs:
                if j.is_alive():j.terminate()
            for j in jobs:j.join()
            raise RuntimeError('Training incomplete; no automatic retry')
        time.sleep(5)
    for j in jobs:j.join()
    assert all(j.exitcode==0 for j in jobs)
    assert all((OUT/f'selection_{a}_{s}.json').exists() for a in ARMS for s in SEEDS)
    save('training_complete.json',dict(models=9,test_evaluation_starts_now=True,updated_unix=time.time()))
    jobs=[ctx.Process(target=evaluator,args=(config,i,SEEDS[i::workers])) for i in range(workers)]
    for j in jobs:j.start()
    for j in jobs:j.join()
    assert all(j.exitcode==0 for j in jobs),'Evaluation failed'
    aggregate(config)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True);save('failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START));raise
