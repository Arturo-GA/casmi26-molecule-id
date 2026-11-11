"""Exploratory held-out evaluation, no test-based selection or deployment."""
def aggregate(config):
    panel=read(Path(config['r6'])/'panel.json')
    ids=None;values={a:[] for a in ('frozen','global','peaks')};ranked={a:[] for a in values}
    with np.load(Path(config['r6'])/'arrays.npz') as a:hard=a['hard']
    for seed in SEEDS:
        base_ranks=None
        for arm in ARMS:
            with np.load(OUT/f'evaluation_{arm}_{seed}.npz') as a:
                if ids is None:ids=a['ids'].copy()
                else:np.testing.assert_array_equal(ids,a['ids'])
                if base_ranks is None:base_ranks=a['baseline_ranks'].copy()
                else:np.testing.assert_array_equal(base_ranks,a['baseline_ranks'])
                ranked[arm].append(a['ranks'].copy());values[arm].append(rr(a['ranks']))
        ranked['frozen'].append(base_ranks);values['frozen'].append(rr(base_ranks))
    values={a:np.stack(v) for a,v in values.items()};ranked={a:np.stack(v) for a,v in ranked.items()}
    rows=[panel[i] for i in ids];source=np.array([r['source'] for r in rows]);enveda=np.array([r['split']=='evaluation' for r in rows])
    masks=dict(enveda_new=enveda,ood_all=~enveda,hard=hard[ids],enveda_hard=enveda&hard[ids])
    for s in sorted(set(source)):masks['source_'+s]=source==s
    panels={}
    for name,mask in masks.items():
        if not mask.any():continue
        selected=[r for r,m in zip(rows,mask) if m];arms={};comparisons={}
        for arm in values:
            v=values[arm][:,mask];r=ranked[arm][:,mask]
            arms[arm]=dict(mrr25=float(v.mean()),per_seed=v.mean(1).tolist(),top1=float((r==1).mean()),recall25=float((r<=25).mean()))
        for arm,base in [('peaks','global'),('peaks','frozen'),('global','frozen')]:
            comparison=paired_interval(values[arm][:,mask]-values[base][:,mask],selected)
            comparison.update(top1_fixed_per_seed=(((ranked[arm][:,mask]==1)&(ranked[base][:,mask]!=1)).sum(1)).tolist(),
                top1_lost_per_seed=(((ranked[arm][:,mask]!=1)&(ranked[base][:,mask]==1)).sum(1)).tolist())
            comparisons[arm+'_minus_'+base]=comparison
        panels[name]=dict(n=int(mask.sum()),arms=arms,comparisons=comparisons)
    primary=panels['enveda_new']['comparisons']['peaks_minus_global']
    gate=dict(primary_ci_positive=primary['ci95'][0]>0,three_seeds_positive=all(x>0 for x in primary['per_seed_delta']),
        frozen_ci_positive=panels['enveda_new']['comparisons']['peaks_minus_frozen']['ci95'][0]>0,
        other_sources_nondegrading=panels['ood_all']['comparisons']['peaks_minus_frozen']['delta_mrr25']>=0)
    gate['prioritize_for_fresh_confirmation']=all(gate.values())
    result=dict(status='COMPLETE',experiment='R7-PEAK-MOTIF-RESIDUAL',primary=primary,gate=gate,panels=panels,
        selection=[read(OUT/f'selection_{a}_{s}.json') for a in ARMS for s in SEEDS],
        kernel_sha256=sha(__file__),r7_manifest_sha256=sha(Path(config['r7'])/'r7_manifest.json'),
        r6_manifest_sha256=sha(Path(config['r6'])/'input_manifest.json'),
        exploratory_reused_test=True,independent_confirmation=False,oracle_formula=False,competition_submission=False,
        limitations=['Previously inspected R6 evaluation panel','Not a leaderboard estimate','No multiplicity correction for secondary comparisons',
            'Frozen backbone trained on the same training queries as heads, not OOF stacking','Cannot repair cross-formula ordering'],
        elapsed_seconds=time.monotonic()-START)
    save('metrics.json',result);save('evaluation_ids.json',rows);log('COMPLETE '+json.dumps(dict(primary=primary,gate=gate)))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.preflight_only:
        torch.set_num_threads(1);preflight(torch.device('cpu'));return
    if not torch.cuda.is_available():raise RuntimeError('GPU required; refuse CPU fallback')
    if (OUT/'metrics.json').exists():raise RuntimeError('Already complete; refuse duplicate run')
    root=Path('/kaggle/input')
    p7=next(p for p in root.rglob('r7_manifest.json') if read(p).get('experiment')=='R7-PEAK-MOTIF-RESIDUAL')
    p6=next(p for p in root.rglob('input_manifest.json') if read(p).get('experiment')=='R6-MULTIVIEW-TRANSFER')
    manifest=read(p7)
    assert sha(p6)==manifest['r6_input_manifest_sha256']
    for name,h in manifest['files'].items():assert sha(p7.parent/name)==h,name
    weights=next(p.parent for p in root.rglob('model_late_8601.pt') if sha(p)==manifest['weights']['model_late_8601.pt'])
    for name,h in manifest['weights'].items():assert sha(weights/name)==h,name
    config=dict(r6=str(p6.parent),r7=str(p7.parent),weights=str(weights),cache='/kaggle/temp/casmi_r7_cache')
    Path(config['cache']).mkdir(parents=True,exist_ok=True)
    import shutil
    assert shutil.disk_usage(config['cache']).free>8*1024**3,'Need 8 GiB free for three frozen feature caches'
    workers=min(2,torch.cuda.device_count());deadline=time.time()+19800
    save('run_identity.json',dict(kernel_sha256=sha(__file__),config=config,gpus=[torch.cuda.get_device_name(i) for i in range(workers)],
        started_unix=time.time(),deadline_unix=deadline,workers=workers,torch_version=torch.__version__,numpy_version=np.__version__))
    ctx=multiprocessing.get_context('spawn')
    process=ctx.Process(target=probe,args=(config,deadline,workers));process.start();process.join()
    if process.exitcode:raise RuntimeError('Preflight or benchmark failed; no full training')
    epochs=read(OUT/'resource_plan.json')['max_epochs'];tasks=ctx.Queue()
    for seed in SEEDS:tasks.put(seed)
    for _ in range(workers):tasks.put(None)
    processes=[ctx.Process(target=training_worker,args=(config,i,tasks,epochs,deadline)) for i in range(workers)]
    for p in processes:p.start()
    while any(p.is_alive() for p in processes):
        if any(p.exitcode not in (None,0) for p in processes) or time.time()>deadline+30:
            for p in processes:
                if p.is_alive():p.terminate()
            for p in processes:p.join()
            raise RuntimeError('Bounded training failed/incomplete; checkpoints preserved, no automatic relaunch')
        time.sleep(5)
    for p in processes:p.join()
    if any(p.exitcode for p in processes):raise RuntimeError('Training worker failed')
    assert all((OUT/f'selection_{a}_{s}.json').exists() for a in ARMS for s in SEEDS)
    save('training_complete.json',dict(models=6,test_evaluation_starts_now=True,updated_unix=time.time()))
    processes=[ctx.Process(target=evaluation_worker,args=(config,i,SEEDS[i::workers])) for i in range(workers)]
    for p in processes:p.start()
    for p in processes:p.join()
    if any(p.exitcode for p in processes):raise RuntimeError('Evaluation failed; weights retained')
    aggregate(config)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True);save('failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START));raise
