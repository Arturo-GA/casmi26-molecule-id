HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/'results'

def progress(stage,**extra):
    save('run_state.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),elapsed_seconds=time.monotonic()-START,**extra))
    log('STAGE '+stage+' '+json.dumps(extra))

def verified_config():
    manifest=read(HERE/'build_manifest.json')
    assert sha(__file__)==manifest['kernel_sha256'],'Kernel changed after build'
    config=dict(r6=str(ROOT/'r6_multiview_transfer_gpu/upload'),r8=str(ROOT/'r8_physical_evidence_gpu/upload'),
        weights=str(ROOT/'r6_multiview_transfer_gpu/remote_output'),r8_output=str(ROOT/'r8_physical_evidence_gpu/remote_output'),cache=str(HERE/'cache'))
    assert sha(Path(config['r6'])/'input_manifest.json')==manifest['r6_manifest_sha256']
    assert sha(Path(config['r8'])/'r8_manifest.json')==manifest['r8_manifest_sha256']
    for folder,name in [('r6','input_manifest.json'),('r8','r8_manifest.json')]:
        for filename,expected in read(Path(config[folder])/name)['files'].items():
            assert sha(Path(config[folder])/filename)==expected,(folder,filename)
    for filename,expected in manifest['weights'].items():
        folder='weights' if filename.startswith('model_late_') else 'r8_output'
        assert sha(Path(config[folder])/filename)==expected,filename
    for filename,expected in manifest['source_files'].items():
        assert sha(ROOT.parent/filename)==expected,filename
    return config,manifest

def main():
    import platform,sys
    p=argparse.ArgumentParser();p.add_argument('--preflight-only',action='store_true');args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    # An OS lock is released even on a crash. A second process cannot launch this experiment.
    import msvcrt
    lock=(HERE/'run.lock').open('a+b');lock.seek(0)
    if lock.read(1)==b'':lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    assert not (OUT/'metrics.json').exists(),'R11 already completed; refuse duplicate run'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert torch.cuda.is_available(),'CUDA required'
    torch.cuda.set_device(0);device=torch.device('cuda',0)
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/total),0)
    config,manifest=verified_config()
    preflight(device)
    identity=dict(kernel_sha256=sha(__file__),config=config,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,numpy=np.__version__,
        python=sys.executable,platform=platform.platform(),cpu_threads=1,cpu_affinity_mask=1,gpu_allocator_cap_gib=6.,
        inputs_verified=True,frozen_checkpoints_verified=len(manifest['weights']),pid=os.getpid(),started_unix=time.time())
    if args.preflight_only:
        save('local_preflight.json',dict(status='PASS',**identity));log('LOCAL PREFLIGHT PASS');return
    deadline=time.time()+7200;identity['deadline_unix']=deadline;save('run_identity.json',identity)
    for seed in SEEDS:
        progress('BUILDING_CACHE',seed=seed,deadline_unix=deadline)
        build_cache(config,seed,device,deadline);cache=Cache(config,seed,device)
        if seed==SEEDS[0]:
            control_preflight(cache)
            benchmark(cache,deadline,read(OUT/f'cache_audit_{seed}.json')['elapsed_seconds'])
        for arm in NEW_ARMS:
            progress('TRAINING',seed=seed,arm=arm,deadline_unix=deadline)
            fit(cache,arm,24,deadline)
        del cache;torch.cuda.empty_cache()
    models={f'model_{a}_{s}.pt':sha(OUT/f'model_{a}_{s}.pt') for a in NEW_ARMS for s in SEEDS}
    assert all((OUT/f'selection_{a}_{s}.json').exists() for a in NEW_ARMS for s in SEEDS)
    save('training_complete.json',dict(new_models=6,hashes=models,test_evaluation_starts_now=True,updated_unix=time.time()))
    for seed in SEEDS:
        assert time.time()<deadline,'Evaluation deadline exceeded'
        cache=Cache(config,seed,device)
        ids=np.array([i for i,r in enumerate(cache.panel) if r['split'] not in ('train','validation')],np.int64)
        for arm in REFERENCE_ARMS+NEW_ARMS:
            assert time.time()<deadline,'Evaluation deadline exceeded'
            progress('EVALUATING',seed=seed,arm=arm)
            path=(OUT if arm in NEW_ARMS else Path(config['r8_output']))/f'model_{arm}_{seed}.pt'
            expected=models[path.name] if arm in NEW_ARMS else manifest['weights'][path.name]
            assert sha(path)==expected
            ck=torch.load(path,map_location=device,weights_only=True);assert ck['arm']==arm and ck['seed']==seed
            if arm in NEW_ARMS:assert ck['kernel_sha256']==sha(__file__)
            model=Head().to(device);model.load_state_dict(ck['state_dict'])
            result=predict(model,cache,ids,arm);np.savez_compressed(OUT/f'evaluation_{arm}_{seed}.npz',**result)
            del model,ck,result
        del cache;torch.cuda.empty_cache()
    progress('AUDITING_AND_AGGREGATING');aggregate(config)
    save('completion.json',dict(status='COMPLETE_AUDITED',elapsed_seconds=time.monotonic()-START,
        peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,peak_cuda_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
        output_sha256={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.npz','.pt')},competition_submission=False))
    progress('COMPLETE_AUDITED')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True)
        save('failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START,updated_unix=time.time()))
        progress('FAILED',error=repr(exc));raise
