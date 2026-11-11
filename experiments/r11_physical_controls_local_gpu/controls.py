"""These are the only changes to the R8 model inputs."""
OriginalCache=Cache
NEW_ARMS=('descriptors','permuted_all')
REFERENCE_ARMS=('coverage','differential','scrambled')
ARMS=NEW_ARMS

class Cache(OriginalCache):
    def batch(self,qids,rows,arm):
        if arm in REFERENCE_ARMS:return super().batch(qids,rows,arm)
        assert arm in NEW_ARMS,arm
        batch=super().batch(qids,rows,'differential')
        if arm=='descriptors':batch['phase']=torch.zeros_like(batch['phase'])
        else:
            ix=torch.tensor(rows,device=self.device,dtype=torch.long)
            batch['phase']=self.phase[self.shuffle[ix]].float()
        return batch

def control_preflight(cache):
    ids=cache.train_ids[:8];rows=cache.train_rows[ids];safe=np.where(rows>=0,rows,rows[:,:1]);qids=np.repeat(ids,17);flat=safe.ravel()
    reference=cache.batch(qids,flat,'differential');desc=cache.batch(qids,flat,'descriptors');permuted=cache.batch(qids,flat,'permuted_all')
    assert torch.count_nonzero(desc['phase'])==0
    for name in ('meta','valid','structure'):
        torch.testing.assert_close(desc[name],reference[name],atol=0,rtol=0)
        torch.testing.assert_close(permuted[name],reference[name],atol=0,rtol=0)
    torch.testing.assert_close(permuted['phase'],cache.phase[cache.shuffle[torch.tensor(flat,device=cache.device)]].float(),atol=0,rtol=0)
    # Verify the full fixed permutation, not only the sampled training batch.
    permutation=cache.shuffle.cpu().numpy();q=np.repeat(np.arange(len(cache.panel)),cache.counts)
    assert np.array_equal(q,q[permutation])
    assert np.array_equal(np.sort(permutation),np.arange(len(permutation)))
    molecules=read(Path(cache.config['r6'])/'molecules.json');_,formula=np.unique([r['formula'] for r in molecules],return_inverse=True)
    assert np.array_equal(formula[cache.cids],formula[cache.cids[permutation]])
    report=dict(status='PASS',rows=len(permutation),rows_assigned_to_different_candidate=int(np.sum(permutation!=np.arange(len(permutation)))),
        descriptor_phase_exactly_zero=True,recipient_structure_and_metadata_preserved=True,permutation_bijective=True,query_and_formula_preserved=True)
    save('control_preflight.json',report);log('CONTROL PREFLIGHT '+json.dumps(report))

def benchmark(cache,deadline,first_cache_seconds):
    measured={}
    for arm in NEW_ARMS:
        seed_all(11000);model=Head().to(cache.device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        ids=cache.train_ids[:BATCH]
        for _ in range(2):step(model,opt,cache,ids,arm)
        torch.cuda.synchronize();t=time.monotonic()
        for _ in range(8):step(model,opt,cache,ids,arm)
        torch.cuda.synchronize();seconds=(time.monotonic()-t)/8
        t=time.monotonic();predict(model,cache,cache.splits['validation'],arm);torch.cuda.synchronize();validation=time.monotonic()-t
        measured[arm]=dict(step_seconds=seconds,validation_seconds=validation,epoch_seconds=1.5*(math.ceil(len(cache.train_ids)/BATCH)*seconds+validation))
        del model,opt;torch.cuda.empty_cache()
    remaining=2*first_cache_seconds+len(SEEDS)*24*sum(v['epoch_seconds'] for v in measured.values())+480
    result=dict(status='PASS',new_models=6,max_epochs=24,measurements=measured,first_cache_seconds=first_cache_seconds,
        estimated_upper_remaining_seconds=remaining,hard_timeout_seconds=7200,deadline_unix=deadline)
    save('resource_plan.json',result);log('RESOURCE PLAN '+json.dumps(result))
    assert remaining<deadline-time.time(),'Not enough budget for the matched24-epoch experiment; do not silently shorten controls'

def aggregate(config):
    panel=read(Path(config['r6'])/'panel.json');arms=REFERENCE_ARMS+NEW_ARMS;loaded={a:[] for a in ('frozen',)+arms};ids=None;rank_checks=0
    with np.load(Path(config['r6'])/'arrays.npz') as a:offsets=a['offsets'];truth=a['truth'];cids=a['cand_ids']
    molecules=read(Path(config['r6'])/'molecules.json');formulas=np.array([r['formula'] for r in molecules]);isomer_rr={a:[] for a in ('frozen',)+arms};isomer_n=None
    drift=[]
    for seed in SEEDS:
        base=None;base_scores=None
        for arm in arms:
            with np.load(OUT/f'evaluation_{arm}_{seed}.npz') as saved:
                if ids is None:ids=saved['ids'].copy()
                else:np.testing.assert_array_equal(ids,saved['ids'])
                scores=saved['scores'].copy();raw=saved['base_scores'].copy();ranks=saved['ranks'].copy();baseline=saved['baseline_ranks'].copy()
                assert np.isfinite(scores).all() and np.isfinite(raw).all()
                assert np.abs(saved['residual']).max()<=4.00001
                if base is None:base=baseline;base_scores=raw
                else:np.testing.assert_array_equal(base,baseline);np.testing.assert_array_equal(base_scores,raw)
            cursor=0;rrs=[];brr=[];eligible=[]
            for j,i in enumerate(ids):
                count=offsets[i+1]-offsets[i];end=cursor+count;t=truth[i];values=scores[cursor:end];frozen=raw[cursor:end]
                expected=10**9 if t<0 else 1+int(sum(values[k]>=values[t]-1e-6 for k in range(count) if k!=t))
                expect_base=10**9 if t<0 else 1+int(sum(frozen[k]>=frozen[t]-1e-6 for k in range(count) if k!=t))
                assert ranks[j]==expected and baseline[j]==expect_base,(arm,seed,int(i));rank_checks+=2
                mids=cids[offsets[i]:offsets[i+1]]
                group=np.flatnonzero(formulas[mids]==formulas[mids[t]]) if t>=0 else np.array([],int)
                has=len(group)>=2;eligible.append(has)
                # True formula is used ONLY for an offline diagnostic, never to rank/select candidates.
                ir=1+int(sum(values[k]>=values[t]-1e-6 for k in group if k!=t)) if has else 10**9
                br=1+int(sum(frozen[k]>=frozen[t]-1e-6 for k in group if k!=t)) if has else 10**9
                rrs.append(ir);brr.append(br);cursor=end
            assert cursor==len(scores);loaded[arm].append(ranks);isomer_rr[arm].append(rr(np.array(rrs)))
            if arm==arms[0]:isomer_rr['frozen'].append(rr(np.array(brr)))
            if isomer_n is None:isomer_n=np.array(eligible,bool)
            else:np.testing.assert_array_equal(isomer_n,np.array(eligible,bool))
            if arm in REFERENCE_ARMS:
                with np.load(Path(config['r8_output'])/f'evaluation_{arm}_{seed}.npz') as old:
                    np.testing.assert_array_equal(ids,old['ids'])
                    drift.append(dict(arm=arm,seed=seed,max_base_score_difference=float(np.abs(raw-old['base_scores']).max()),
                        changed_baseline_ranks=int(np.sum(baseline!=old['baseline_ranks'])),max_residual_difference=float(np.abs((scores-raw)-old['residual']).max()),changed_combined_ranks=int(np.sum(ranks!=old['ranks']))))
        loaded['frozen'].append(base)
    loaded={a:np.stack(v) for a,v in loaded.items()};values={a:rr(v) for a,v in loaded.items()};isomer_rr={a:np.stack(v) for a,v in isomer_rr.items()}
    rows=[panel[i] for i in ids];source=np.array([r['source'] for r in rows]);enveda=source=='enveda-180'
    masks=dict(enveda=enveda,ood=~enveda,multiview=np.array([r['n_views']>=2 for r in rows]))
    for src in sorted(set(source)):masks['source_'+src]=source==src
    with np.load(Path(config['r6'])/'arrays.npz') as a:known=(a['metadata'][ids,:,3]*a['view_valid'][ids]).sum(1)>0
    masks['known_energy']=known;masks['unknown_energy']=~known
    contrasts=[('differential','descriptors'),('coverage','descriptors'),('differential','permuted_all'),('permuted_all','descriptors')]+[(a,'frozen') for a in arms]
    panels={}
    for name,mask in masks.items():
        if not mask.any():continue
        selected=[r for r,k in zip(rows,mask) if k]
        comparison={a+'_minus_'+b:paired_interval(values[a][:,mask]-values[b][:,mask],selected) for a,b in contrasts}
        iso=mask&isomer_n;iso_rows=[r for r,k in zip(rows,iso) if k]
        panels[name]=dict(n=int(mask.sum()),arms={a:dict(mrr25=float(v[:,mask].mean()),per_seed=v[:,mask].mean(1).tolist(),top1=float((loaded[a][:,mask]==1).mean()),recall25=float((loaded[a][:,mask]<=25).mean())) for a,v in values.items()},comparisons=comparison,
            within_true_formula_diagnostic=dict(n=int(iso.sum()),not_a_retrieval_metric=True,mrr={a:float(v[:,iso].mean()) for a,v in isomer_rr.items()} if iso.any() else {},
                differential_minus_permuted=paired_interval(isomer_rr['differential'][:,iso]-isomer_rr['permuted_all'][:,iso],iso_rows) if iso.any() else None))
    primary=panels['ood']['comparisons']['differential_minus_descriptors'];specific=panels['ood']['comparisons']['differential_minus_permuted_all']
    report=dict(status='COMPLETE_AUDITED',experiment='R11-PHYSICAL-CONTROLS',primary=primary,
        evidence_beyond_descriptors=primary['ci95'][0]>0 and min(primary['per_seed_delta'])>0,
        evidence_beyond_within_formula_permutation=specific['ci95'][0]>0 and min(specific['per_seed_delta'])>0,
        panels=panels,audit=dict(status='PASS',independently_recomputed_ranks=rank_checks,paired_baseline_identical=True),numerical_drift_vs_t4=drift,
        selection=[read(OUT/f'selection_{a}_{s}.json') for a in NEW_ARMS for s in SEEDS],
        exploratory_reused_panels=True,independent_confirmation=False,competition_submission=False,kernel_sha256=sha(__file__),elapsed_seconds=time.monotonic()-START)
    save('metrics.json',report);save('evaluation_ids.json',rows)
    log('R11 COMPLETE '+json.dumps(dict(primary=primary,evidence_beyond_descriptors=report['evidence_beyond_descriptors'],evidence_beyond_within_formula_permutation=report['evidence_beyond_within_formula_permutation'],seconds=report['elapsed_seconds'])))
