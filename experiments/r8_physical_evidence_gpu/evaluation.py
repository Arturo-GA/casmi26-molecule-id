def aggregate(config):
    panel=read(Path(config['r6'])/'panel.json');ids=None;ranked={a:[] for a in ('frozen',)+ARMS}
    for seed in SEEDS:
        base=None
        for arm in ARMS:
            with np.load(OUT/f'evaluation_{arm}_{seed}.npz') as a:
                if ids is None:ids=a['ids'].copy()
                else:np.testing.assert_array_equal(ids,a['ids'])
                if base is None:base=a['baseline_ranks'].copy()
                else:np.testing.assert_array_equal(base,a['baseline_ranks'])
                ranked[arm].append(a['ranks'].copy())
        ranked['frozen'].append(base)
    ranked={a:np.stack(v) for a,v in ranked.items()};values={a:rr(v) for a,v in ranked.items()}
    rows=[panel[i] for i in ids];source=np.array([r['source'] for r in rows]);enveda=source=='enveda-180'
    with np.load(Path(config['r6'])/'arrays.npz') as a:hard=a['hard'][ids]
    masks=dict(enveda=enveda,ood=~enveda,hard=hard,enveda_hard=enveda&hard)
    for s in sorted(set(source)):masks['source_'+s]=source==s
    panels={}
    for name,mask in masks.items():
        selected=[r for r,k in zip(rows,mask) if k];comparisons={}
        for arm,base in [('differential','coverage'),('differential','scrambled'),('differential','frozen'),('coverage','frozen')]:
            report=paired_interval(values[arm][:,mask]-values[base][:,mask],selected)
            report.update(top1_fixed_per_seed=(((ranked[arm][:,mask]==1)&(ranked[base][:,mask]!=1)).sum(1)).tolist(),
                top1_lost_per_seed=(((ranked[arm][:,mask]!=1)&(ranked[base][:,mask]==1)).sum(1)).tolist())
            comparisons[arm+'_minus_'+base]=report
        panels[name]=dict(n=int(mask.sum()),comparisons=comparisons,arms={a:dict(mrr25=float(v[:,mask].mean()),per_seed=v[:,mask].mean(1).tolist(),
            top1=float((ranked[a][:,mask]==1).mean()),recall25=float((ranked[a][:,mask]<=25).mean())) for a,v in values.items()})
    primary=panels['enveda']['comparisons']['differential_minus_coverage']
    gate=dict(primary_ci_positive=primary['ci95'][0]>0,three_seeds_positive=all(v>0 for v in primary['per_seed_delta']),
        frozen_ci_positive=panels['enveda']['comparisons']['differential_minus_frozen']['ci95'][0]>0,
        exceeds_scrambled=panels['enveda']['comparisons']['differential_minus_scrambled']['delta_mrr25']>0,
        other_sources_nondegrading=panels['ood']['comparisons']['differential_minus_frozen']['delta_mrr25']>=0)
    gate['prioritize_for_fresh_confirmation']=all(gate.values())
    result=dict(status='COMPLETE',experiment='R8-PHYSICAL-EVIDENCE',primary=primary,gate=gate,panels=panels,
        selection=[read(OUT/f'selection_{a}_{s}.json') for a in ARMS for s in SEEDS],kernel_sha256=sha(__file__),
        r8_manifest_sha256=sha(Path(config['r8'])/'r8_manifest.json'),r6_manifest_sha256=sha(Path(config['r6'])/'input_manifest.json'),
        exploratory_reused_test=True,independent_confirmation=False,oracle_formula=False,competition_submission=False,elapsed_seconds=time.monotonic()-START)
    save('metrics.json',result);save('evaluation_ids.json',rows);log('COMPLETE '+json.dumps(dict(primary=primary,gate=gate)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--preflight-only',action='store_true');p.add_argument('--cpu',action='store_true');args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.preflight_only:torch.set_num_threads(1);preflight(torch.device('cpu' if args.cpu else 'cuda'));return
    assert torch.cuda.is_available(),'GPU required';assert not (OUT/'metrics.json').exists(),'Already complete'
    root=Path('/kaggle/input');p8=next(p for p in root.rglob('r8_manifest.json') if read(p).get('experiment')=='R8-PHYSICAL-EVIDENCE');manifest=read(p8)
    for name,h in manifest['files'].items():assert sha(p8.parent/name)==h
    p6=next(p for p in root.rglob('input_manifest.json') if sha(p)==manifest['r6_manifest_sha256'])
    weights=next(p.parent for p in root.rglob('model_late_8601.pt') if sha(p)==manifest['weights']['model_late_8601.pt'])
    for name,h in manifest['weights'].items():assert sha(weights/name)==h
    config=dict(r6=str(p6.parent),r8=str(p8.parent),weights=str(weights),cache='/kaggle/temp/r8_cache')
    workers=min(2,torch.cuda.device_count());deadline=time.time()+9000
    save('run_identity.json',dict(kernel_sha256=sha(__file__),config=config,workers=workers,gpus=[torch.cuda.get_device_name(i) for i in range(workers)],started_unix=time.time(),deadline_unix=deadline))
    ctx=multiprocessing.get_context('spawn');job=ctx.Process(target=probe,args=(config,deadline,workers));job.start();job.join()
    if job.exitcode:raise RuntimeError('GPU preflight/benchmark failed')
    epochs=read(OUT/'resource_plan.json')['max_epochs'];tasks=ctx.Queue()
    for seed in SEEDS:tasks.put(seed)
    for _ in range(workers):tasks.put(None)
    jobs=[ctx.Process(target=training_worker,args=(config,i,tasks,epochs,deadline)) for i in range(workers)]
    for j in jobs:j.start()
    while any(j.is_alive() for j in jobs):
        if any(j.exitcode not in (None,0) for j in jobs) or time.time()>deadline+30:
            for j in jobs:
                if j.is_alive():j.terminate()
            for j in jobs:j.join()
            raise RuntimeError('Bounded comparison incomplete; checkpoints preserved')
        time.sleep(5)
    for j in jobs:j.join()
    assert all(j.exitcode==0 for j in jobs)
    assert all((OUT/f'selection_{a}_{s}.json').exists() for a in ARMS for s in SEEDS)
    save('training_complete.json',dict(models=9,test_evaluation_starts_now=True,updated_unix=time.time()))
    jobs=[ctx.Process(target=evaluation_worker,args=(config,i,SEEDS[i::workers])) for i in range(workers)]
    for j in jobs:j.start()
    for j in jobs:j.join()
    assert all(j.exitcode==0 for j in jobs)
    aggregate(config)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True);save('failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START));raise
