"""Primary source-weighted paired evaluation; test is never used to select epochs."""
def dependency_groups(rows):
    parent=list(range(len(rows)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        for field in ('formula','scaffold'):
            k=(field,r[field])
            if k in seen:parent[root(i)]=root(seen[k])
            else:seen[k]=i
    return np.unique([root(i) for i in range(len(rows))],return_inverse=True)[1]

def paired_interval(differences,rows,equal_source=False):
    # Same Poisson weight for every query in a dependent formula/scaffold group,
    # including groups crossing sources. Normalize within each source, then average.
    groups=dependency_groups(rows);ng=int(groups.max())+1
    sources=sorted({r['source'] for r in rows}) if equal_source else ['all'];means=[];sums=[];counts=[]
    for src in sources:
        mask=np.array([r['source']==src or src=='all' for r in rows]);means.append(differences[:,mask].mean(1))
        sums.append(np.bincount(groups[mask],weights=differences[:,mask].mean(0),minlength=ng));counts.append(np.bincount(groups[mask],minlength=ng))
    sums=np.stack(sums);counts=np.stack(counts);rng=np.random.default_rng(20261029);draws=[]
    while sum(map(len,draws))<2000:
        weights=rng.poisson(1.,size=(2200,ng));den=weights@counts.T;ok=(den>0).all(1)
        draws.append(((weights[ok]@sums.T)/den[ok]).mean(1))
    boot=np.concatenate(draws)[:2000];means=np.stack(means)
    return dict(delta_mrr25=float(means.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
        per_seed_delta=means.mean(0).tolist(),per_source_delta={s:float(v.mean()) for s,v in zip(sources,means)},
        n=len(rows),dependency_groups=ng,bootstrap='Poisson grouped, source-normalized' if equal_source else 'Poisson grouped')

def aggregate(path):
    path=Path(path);panel=json.loads((path/'panel.json').read_text());manifest=json.loads((path/'input_manifest.json').read_text())
    loaded={};ids=None
    for arm in ARMS:
        loaded[arm]={mode:[] for mode in ('multi','single')}
        for seed in SEEDS:
            with np.load(OUT/f'evaluation_{arm}_{seed}.npz') as a:
                if ids is None:ids=a['ids'].copy()
                else:np.testing.assert_array_equal(ids,a['ids'])
                for mode in ('multi','single'):loaded[arm][mode].append(a[mode+'_ranks'].copy())
        loaded[arm]={mode:np.stack(values) for mode,values in loaded[arm].items()}
    rows=[panel[i] for i in ids];source=np.array([r['source'] for r in rows]);split=np.array([r['split'] for r in rows]);views=np.array([r['n_views'] for r in rows])
    masks={'enveda_new':split=='evaluation','ood_all':split!='evaluation',
           'ood_primary_multiview':(views>=2)&np.isin(source,manifest['primary_sources'])}
    for src in manifest['primary_sources']:
        masks['ood_'+src]=source==src;masks['ood_'+src+'_multiview']=(source==src)&(views>=2)
    masks['multi_adduct']=np.array([r['has_multi_adduct'] for r in rows]);masks['both_polarities']=np.array([r['has_both_polarities'] for r in rows])
    with np.load(path/'arrays.npz') as a:masks['hard']=a['hard'][ids]
    pool_sizes=np.array([r['candidate_count'] for r in rows])
    for name,low,high in [('2_7',2,8),('8_31',8,32),('32_127',32,128),('128_plus',128,10**9)]:masks['pool_'+name]=(pool_sizes>=low)&(pool_sizes<high)
    panels={}
    for name,mask in masks.items():
        if not mask.any():continue
        selected=[r for r,m in zip(rows,mask) if m];arms={};values={}
        for arm in ARMS:
            mat=loaded[arm]['multi'][:,mask];single=loaded[arm]['single'][:,mask];values[arm]=rr(mat)
            arms[arm]=dict(mrr25=float(rr(mat).mean()),per_seed=rr(mat).mean(1).tolist(),top1=float((mat==1).mean()),recall25=float((mat<=25).mean()),
                single_view_mrr25=float(rr(single).mean()),multi_minus_single=float((rr(mat)-rr(single)).mean()))
        comparisons={}
        for arm,base in [('consistent','late'),('joint','late'),('consistent','joint')]:
            comparisons[arm+'_minus_'+base]=paired_interval(values[arm]-values[base],selected,equal_source=name=='ood_primary_multiview')
        panels[name]=dict(n=len(selected),retrieval_coverage=float(np.mean([r['retrieval_hit'] for r in selected])),arms=arms,comparisons=comparisons)
    primary=panels['ood_primary_multiview']['comparisons']['consistent_minus_late']
    gate=dict(primary_ci_positive=primary['ci95'][0]>0,three_seeds_positive=all(x>0 for x in primary['per_seed_delta']),
        at_least_two_sources_positive=sum(v>0 for v in primary['per_source_delta'].values())>=2,
        enveda_nondegrading=panels['enveda_new']['comparisons']['consistent_minus_late']['delta_mrr25']>=0)
    gate['passed']=all(gate.values())
    result=dict(status='COMPLETE',experiment='R6-MULTIVIEW-TRANSFER',primary=primary,gate=gate,panels=panels,
        oracle_formula=False,force_true_candidate=False,not_leaderboard_estimate=True,input_manifest_sha256=sha(path/'input_manifest.json'),
        kernel_sha256=sha(__file__),source_catalog='official train eligible structures, not 18M public catalog',
        selection=[json.loads((OUT/f'selection_{arm}_{seed}.json').read_text()) for arm in ARMS for seed in SEEDS],
        elapsed_seconds=time.monotonic()-START)
    save('metrics.json',result);save('evaluation_ids.json',rows);log('COMPLETE '+json.dumps(dict(primary=primary,gate=gate)))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input');parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    path=Path(args.input) if args.input else next(p.parent for p in Path('/kaggle/input').rglob('input_manifest.json') if json.loads(p.read_text()).get('experiment')=='R6-MULTIVIEW-TRANSFER')
    if args.preflight_only:
        torch.set_num_threads(1);preflight(Data(path,torch.device('cpu')));return
    if not torch.cuda.is_available():raise RuntimeError('GPU required; no CPU fallback')
    if (OUT/'metrics.json').exists():raise RuntimeError('Already complete; refuse duplicate run')
    workers=min(2,torch.cuda.device_count());deadline=time.time()+34200
    save('run_identity.json',dict(kernel_sha256=sha(__file__),input_manifest_sha256=sha(path/'input_manifest.json'),workers=workers,
        started_unix=time.time(),training_deadline_unix=deadline,gpus=[torch.cuda.get_device_name(i) for i in range(workers)],
        torch_version=torch.__version__,numpy_version=np.__version__))
    ctx=multiprocessing.get_context('spawn')
    probe=ctx.Process(target=benchmark_worker,args=(str(path),str(OUT),0,workers,deadline));probe.start();probe.join()
    if probe.exitcode:raise RuntimeError('GPU preflight/benchmark failed; no long training launched')
    epochs=json.loads((OUT/'resource_plan.json').read_text())['max_epochs_per_model'];jobs=[(a,s) for s in SEEDS for a in ARMS]
    tasks=ctx.Queue()
    for job in jobs:tasks.put(job)
    for _ in range(workers):tasks.put(None)
    processes=[ctx.Process(target=training_worker,args=(str(path),str(OUT),i,tasks,epochs,deadline)) for i in range(workers)]
    for process in processes:process.start()
    while any(p.is_alive() for p in processes):
        # A worker failure ends the comparison. Preserve the other worker's periodic
        # checkpoint before stopping it; do not spend hours on an incomplete design.
        if any(p.exitcode not in (None,0) for p in processes):
            for p in processes:
                if p.is_alive():p.terminate()
            for p in processes:p.join()
            raise RuntimeError('Worker failed; periodic full checkpoints retained, no automatic rerun')
        if time.time()>deadline+60:
            for p in processes:
                if p.is_alive():p.terminate()
            for p in processes:p.join()
            raise RuntimeError('Bounded training deadline; last full checkpoints retained')
        time.sleep(5)
    for p in processes:p.join()
    if any(p.exitcode for p in processes):raise RuntimeError('Training comparison incomplete')
    assert all((OUT/f'selection_{a}_{s}.json').exists() for a,s in jobs)
    save('training_complete.json',dict(models=9,test_evaluation_starts_now=True,updated_unix=time.time()))
    evaluators=[ctx.Process(target=evaluation_worker,args=(str(path),str(OUT),i,jobs[i::workers])) for i in range(workers)]
    for p in evaluators:p.start()
    for p in evaluators:p.join()
    if any(p.exitcode for p in evaluators):raise RuntimeError('Evaluation failed; trained weights preserved')
    aggregate(path)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True);save('failure.json',dict(status='ERROR',error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START));raise
