from common import *
from core import *

def targets_for(frame):
    keys=read(R35/'ranking/identity_keys.json');lookup={k:i for i,k in enumerate(keys)}
    return np.array([lookup.get(k,-1) for k in frame.key],np.int32)

def score_labeled(features,rows,targets,arm,weight):
    result=[]
    for q in rows:
        ids,scores=query_scores(features,int(q),arm,float(weight))
        values,_=rank_metrics(ids,scores,int(targets[q]));result.append(values)
    return np.array(result)

def selection_guard(candidate,base,rare):
    return dict(recall25_ok=bool(candidate[:,3].mean()>=base[:,3].mean()-.005),
        rare_guard_applied=int(rare.sum())>=20,
        rare_ok=bool(candidate[rare,0].mean()>=base[rare,0].mean()-.02) if rare.sum()>=20 else True)

def choose_weight(metric_grid,base,rare):
    best=0;records=[]
    for k,weight in enumerate(LAMBDAS):
        value=metric_grid[k];guard=selection_guard(value,base,rare)
        eligible=guard['recall25_ok'] and guard['rare_ok']
        records.append(dict(weight=weight,metrics=summarize(value),rare=summarize(value,rare),guards=guard,eligible=bool(eligible)))
        if eligible and value[:,0].mean()>metric_grid[best,:,0].mean()+1e-8:best=k
    if metric_grid[best,:,0].mean()-base[:,0].mean()<.002:best=0
    return best,records

def select(features):
    start=time.monotonic();roster=pd.read_parquet(HERE/'inputs/internal_roster.parquet');targets=targets_for(roster)
    rows=np.flatnonzero(roster.selection_part.to_numpy()==0);rare=roster.rare.to_numpy(bool)[rows]
    base=score_labeled(features,rows,targets,'baseline',0.)
    with np.load(R35/'results/internal_union_20_pretrained_per_query.npz') as z:assert np.allclose(base,z['metrics'][rows],atol=1e-12,rtol=0)
    grids={};chosen={};reports={};winner='baseline';best_mrr=base[:,0].mean()
    for arm in ARMS:
        grid=[]
        for weight in LAMBDAS:grid.append(score_labeled(features,rows,targets,arm,weight))
        grid=np.stack(grid);assert np.allclose(grid[0],base,atol=1e-13,rtol=0)
        index,report=choose_weight(grid,base,rare);chosen[arm]=LAMBDAS[index];reports[arm]=report;grids[arm]=grid
        mrr=float(grid[index,:,0].mean())
        if chosen[arm]>0 and (mrr>best_mrr+1e-8 or (abs(mrr-best_mrr)<=1e-8 and SIMPLE_ORDER.index(arm)<SIMPLE_ORDER.index(winner))):
            winner=arm;best_mrr=mrr
        log('CALIBRATION_A_ARM',arm=arm,weight=chosen[arm],mrr25=mrr,baseline=float(base[:,0].mean()))
    out=HERE/'selection';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'calibration_A_metrics.npz',**grids,rows=rows,baseline=base)
    result=dict(status='WEIGHTS_AND_GLOBAL_WINNER_FROZEN_BEFORE_B',utc=utc(),seconds=time.monotonic()-start,
        weights=chosen,winner=winner,winner_weight=chosen.get(winner,0.),baseline=summarize(base),calibration_A_n=len(rows),
        grid=list(LAMBDAS),reports=reports,internal_feature_sha256=sha(HERE/'features/internal.npz'),
        metrics_sha256=sha(out/'calibration_A_metrics.npz'),development_used_for_selection=False,internal_B_used_for_selection=False,
        internal_context='R34 checkpoint selection and R33 pretraining already used internal identities; not fresh confirmation')
    save(out/'selection.json',result);log('SELECTION_FROZEN',winner=winner,weights=chosen);return result

def choices_from(selection):
    return {'baseline':0.,**selection['weights'],'permuted_counts':selection['weights']['spectral_counts']}

def write_predictions(features,rows,selection,phase):
    out=HERE/f'predictions/{phase}';out.mkdir(parents=True,exist_ok=True);files={}
    for arm,weight in choices_from(selection).items():
        all_ids=[];all_scores=[];offsets=[0]
        for q in rows:
            ids,scores=query_scores(features,int(q),arm,weight);order=np.lexsort((ids,-scores));ids=ids[order];scores=scores[order]
            all_ids.append(ids);all_scores.append(scores);offsets.append(offsets[-1]+len(ids))
        path=out/f'{arm}.npz'
        np.savez_compressed(path,ids=np.concatenate(all_ids).astype(np.int32),scores=np.concatenate(all_scores),offsets=np.array(offsets,np.int64),rows=rows)
        files[path.name]=sha(path)
    result=dict(utc=utc(),phase=phase,files=files,queries=len(rows),weights=choices_from(selection),
        selection_sha256=sha(HERE/'selection/selection.json'),query_labels_used_for_scoring=False)
    save(out/'manifest.json',result);log('PREDICTIONS_FROZEN',phase=phase,queries=len(rows));return result

def evaluate_phase(phase,selection,features):
    out=HERE/f'evaluation/{phase}';out.mkdir(parents=True,exist_ok=True)
    manifest=read(HERE/f'predictions/{phase}/manifest.json')
    for name,digest in manifest['files'].items():assert sha(HERE/f'predictions/{phase}'/name)==digest
    save(out/'label_join.json',dict(utc=utc(),predictions_sha256=sha(HERE/f'predictions/{phase}/manifest.json')))
    if phase=='internal_B':roster=pd.read_parquet(HERE/'inputs/internal_roster.parquet');panel='internal'
    else:
        roster=pd.read_parquet(R32/'data/training_identities.parquet').iloc[np.load(R34/'inputs/development_ids.npy')].reset_index(drop=True);panel='development'
    targets=targets_for(roster);arms={};per={};rows=None
    for arm in choices_from(selection):
        with np.load(HERE/f'predictions/{phase}/{arm}.npz') as z:
            ids=z['ids'];scores=z['scores'];offsets=z['offsets'];current_rows=z['rows']
        if rows is None:rows=current_rows
        assert np.array_equal(rows,current_rows)
        values=[];ranks=[];pools=[]
        for j,q in enumerate(rows):
            lo,hi=offsets[j:j+2];v,r=rank_metrics(ids[lo:hi],scores[lo:hi],int(targets[q]));values.append(v);ranks.append(r);pools.append(hi-lo)
        values=np.array(values);per[arm]=values
        np.savez_compressed(out/f'{arm}_per_query.npz',metrics=values,operational_rank=np.array(ranks),pool_size=np.array(pools),rows=rows)
        arms[arm]=dict(weight=choices_from(selection)[arm],metrics=summarize(values),rare=summarize(values,roster.rare.to_numpy(bool)[rows]),
            response_in_window=int(np.sum(np.array(ranks)>0)),median_pool=float(np.median(pools)))
    with np.load(R35/f'results/{panel}_union_20_pretrained_per_query.npz') as z:assert np.allclose(per['baseline'],z['metrics'][rows],atol=1e-12,rtol=0)
    groups=roster.scaffold_group.to_numpy()[rows];rare=roster.rare.to_numpy(bool)[rows]
    comparisons={}
    for arm in [*ARMS,'permuted_counts']:
        diff=per[arm]-per['baseline'];ci=bootstrap(diff[:,[0,1,3]],groups)
        comparisons[arm]={name:dict(delta=float(diff[:,j].mean()),ci95=ci[k]) for k,(name,j) in enumerate([('mrr25',0),('top1',1),('recall25',3)])}
    spectral_vs={}
    for control in ('acquisition_counts','mass_distance','scratch_counts'):
        diff=per['spectral_counts'][:,0]-per[control][:,0]
        spectral_vs[control]=dict(delta_mrr25=float(diff.mean()),ci95=bootstrap(diff,groups)[0])
    changed=features['permutation'][rows]!=rows
    placebo=dict(changed_queries=int(changed.sum()),coverage=float(changed.mean()))
    if changed.any():
        diff=per['spectral_counts'][changed,0]-per['permuted_counts'][changed,0]
        placebo.update(delta_mrr25=float(diff.mean()),ci95=bootstrap(diff,groups[changed])[0])
    winner=selection['winner'];chosen=per[winner];guard=selection_guard(chosen,per['baseline'],rare)
    if winner=='baseline':delta=dict(delta=0.,ci95=[0.,0.])
    else:delta=comparisons[winner]['mrr25']
    passed=winner!='baseline' and delta['ci95'][0] is not None and delta['ci95'][0]>0 and guard['recall25_ok'] and guard['rare_ok']
    if phase=='development':
        close=read(R32/'data/development_close_neighbors.json');table=pd.read_parquet(R35/'catalogue/representations.parquet',columns=['key','source'])
        coco=set(table.loc[(table.source&2)!=0,'key']);masks={
            'close':np.array([bool(close.get(str(int(i)),[])) for i in roster.molecule_index])[rows],
            'coconut_identity':roster.key.isin(coco).to_numpy()[rows],
            'enveda_membership':roster.libs.astype(str).str.contains('enveda-180',regex=False).to_numpy()[rows]}
        for arm in choices_from(selection):arms[arm]['strata']={k:summarize(per[arm],mask) for k,mask in masks.items()}
    result=dict(status='EVALUATED_'+phase.upper(),utc=utc(),queries=len(rows),arms=arms,vs_baseline=comparisons,
        spectral_vs_controls=spectral_vs,placebo=placebo,winner=winner,winner_delta=delta,guards=guard,gate_pass=bool(passed),
        selection_sha256=sha(HERE/'selection/selection.json'),development_is_observed=True,confirmation_access=False)
    save(out/'results.json',result);log('PHASE_EVALUATED',phase=phase,gate_pass=bool(passed),winner=winner,delta_mrr25=delta['delta']);return result

def finish(selection,b=None,development=None):
    if selection['winner']=='baseline':decision='COMPLETE_INTERNAL_NO_GAIN_PENDING_AUDIT'
    elif b is not None and not b['gate_pass']:decision='COMPLETE_INTERNAL_GATE_NOT_PASSED_PENDING_AUDIT'
    elif development is not None and development['gate_pass']:decision='COMPLETE_POSITIVE_DEVELOPMENT_PENDING_AUDIT'
    else:decision='COMPLETE_DEVELOPMENT_NOT_ESTABLISHED_PENDING_AUDIT'
    result=dict(status=decision,utc=utc(),selection=selection,internal_B=b,development=development,
        no_new_network_training=True,confirmation_access=False,kaggle_submission=False,next_experiment_launched=False)
    save(HERE/'RESULTS.json',result)
    text=['R36 — corrida completada, pendiente auditoria de resultados','',decision,
        'Ganador congelado en A: '+selection['winner'], 'Pesos: '+json.dumps(selection['weights']),
        'Se usan los mismos candidatos20ppm de R35 y logits/propiedades existentes. Sin formula gold como input.','']
    for name,phase in [('Interno B',b),('Desarrollo observado',development)]:
        if phase is None:text.append(name+': no evaluado.');continue
        text.append(name+f": n={phase['queries']}, gate={phase['gate_pass']}")
        for arm,v in phase['arms'].items():
            s=v['metrics'];text.append(f"  {arm}: lambda={v['weight']}, MRR25={s['mrr25']:.6f}, Top1={s['top1']:.4%}, Recall25={s['recall25']:.4%}")
    text+=['','No es score Kaggle ni comparacion con la base publica fuerte. Las reservas siguen cerradas.']
    (HERE/'RESULTS.txt').write_text('\n'.join(text)+'\n',encoding='utf8')
    state(decision,active_process=False,completed_utc=utc(),results_sha256=sha(HERE/'RESULTS.json'))
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:
        f.write('\n\n'+utc()+' R36 FINISHED_PENDING_AUDIT: '+decision+'; selected='+selection['winner']+'; development_evaluated='+str(development is not None)+'. See experiments/r36_composition_reranking/RESULTS.json. R36 did not launch any Kaggle job/submission; other chats separate.\n')

def execute():
    from prepare import build_counts
    build_counts();make_features('internal');features=load_features('internal')
    selected=select(features)
    if selected['winner']=='baseline':finish(selected);return
    rows=np.flatnonzero(pd.read_parquet(HERE/'inputs/internal_roster.parquet').selection_part.to_numpy()==1)
    write_predictions(features,rows,selected,'internal_B');b=evaluate_phase('internal_B',selected,features)
    if not b['gate_pass']:finish(selected,b);return
    del features
    save(HERE/'selection/gate_B_passed.json',dict(utc=utc(),selection_sha256=sha(HERE/'selection/selection.json'),
        internal_B_sha256=sha(HERE/'evaluation/internal_B/results.json'),winner=selected['winner'],weights=selected['weights']))
    make_features('development');features=load_features('development');rows=np.arange(4096)
    write_predictions(features,rows,selected,'development');development=evaluate_phase('development',selected,features)
    finish(selected,b,development)
