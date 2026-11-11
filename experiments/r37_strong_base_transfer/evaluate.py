"""One frozen calibration decision, then observed external evaluation."""
import sys,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from core import *
from rdkit import Chem

def true_position(pool,label):
    keys=[p['key'] for p in pool['identities']]
    return keys.index(label['key']) if label['key'] in keys else -1

def rare_mask(labels):
    return np.array([bool({a.GetAtomicNum() for a in Chem.MolFromSmiles(v['smiles']).GetAtoms()}&{5,14,15,34,53}) for v in labels])

def score_rows(rows,arm,weight_index,grid,pools,mapping):
    values=[];ranks=[]
    for q in rows:
        lo,hi=grid['offsets'][q:q+2];order=grid[arm][weight_index,lo:hi]
        value,rank=metric(order,true_position(pools[q],mapping[pools[q]['molecule_id']]))
        values.append(value);ranks.append(rank)
    return np.array(values),np.array(ranks)

def select():
    assert not (HERE/'selection/selection.json').exists()
    scores=read(HERE/'score_freeze.json')
    for name,digest in scores['files'].items():assert sha(HERE/'predictions'/name)==digest
    grid=load_npz(HERE/'predictions/ranking_grid.npz');pools=read(HERE/'inputs/candidate_pools.json')
    labels=read(R10/'upload/calibration_labels.json');mapping={v['molecule_id']:v for v in labels}
    rows=np.array([q for q,p in enumerate(pools) if p['molecule_id'] in mapping]);assert len(rows)==128
    rare=rare_mask([mapping[pools[q]['molecule_id']] for q in rows])
    base,_=score_rows(rows,'fp',0,grid,pools,mapping)
    selected={};reports={};winner='base';winner_mrr=base[:,0].mean();arrays={}
    for arm in ARMS:
        values=np.stack([score_rows(rows,arm,k,grid,pools,mapping)[0] for k in range(len(ALPHAS))]);arrays[arm]=values
        best=0;items=[]
        for k,alpha in enumerate(ALPHAS):
            gate=guards(values[k],base,rare)
            eligible=gate['recall25'] and gate['top1'] and gate['rare']
            items.append(dict(alpha=alpha,metrics=summary(values[k]),guards=gate,eligible=eligible))
            if eligible and values[k,:,0].mean()>values[best,:,0].mean()+1e-10:best=k
        if values[best,:,0].mean()-base[:,0].mean()<.002:best=0
        selected[arm]=ALPHAS[best];reports[arm]=items;mrr=float(values[best,:,0].mean())
        if selected[arm]>0 and (mrr>winner_mrr+1e-10 or (abs(mrr-winner_mrr)<=1e-10 and SIMPLE.index(arm)<SIMPLE.index(winner))):
            winner=arm;winner_mrr=mrr
    np.savez_compressed(HERE/'selection/calibration_metrics.npz',**arrays,base=base,rows=rows)
    result=dict(status='FROZEN_ON_CALIBRATION_ONLY',utc=utc(),weights=selected,winner=winner,
        calibration_n=len(rows),rare_calibration=int(rare.sum()),grid=list(ALPHAS),reports=reports,
        baseline=summary(base),score_freeze_sha256=sha(HERE/'score_freeze.json'),
        calibration_metrics_sha256=sha(HERE/'selection/calibration_metrics.npz'),evaluation_used_for_selection=False)
    save(HERE/'selection/selection.json',result);log('SELECTION_FROZEN',winner=winner,weights=selected)
    return result

def placebo_scores(pools):
    """This negative control alone uses known formula; not a real prediction arm."""
    labels={v['molecule_id']:v for v in read(R10/'upload/labels.json')}
    data=load_npz(HERE/'inputs/spectra.npz');buckets={}
    for q,pool in enumerate(pools):
        rows=np.flatnonzero(data['query']==q)
        signature=tuple(sorted(zip(data['adduct'][rows].tolist(),data['instrument'][rows].tolist())))
        buckets.setdefault((labels[pool['molecule_id']]['formula'],signature),[]).append(q)
    permutation=np.arange(len(pools))
    for values in buckets.values():
        ordered=sorted(values,key=lambda q:hashlib.sha256(('R37-control|'+pools[q]['molecule_id']).encode()).hexdigest())
        for j,q in enumerate(ordered):permutation[q]=ordered[j-1]
    logits=np.load(HERE/'predictions/pretrained_query_logits.npy',mmap_mode='r');packed=np.load(HERE/'inputs/fingerprints.npy')
    values=[]
    for q,pool in enumerate(pools):
        reps=np.array(sorted({r for item in pool['identities'] for r in item['representations']}));where={int(v):i for i,v in enumerate(reps)}
        scores=np.unpackbits(packed[reps],axis=1).astype(float)@np.asarray(logits[permutation[q]],float)
        values.append(np.array([max(scores[where[r]] for r in item['representations']) for item in pool['identities']]))
    return values,permutation

def evaluate(selection):
    assert not (HERE/'evaluation/results.json').exists()
    pools=read(HERE/'inputs/candidate_pools.json');grid=load_npz(HERE/'predictions/ranking_grid.npz')
    features=load_npz(HERE/'predictions/candidate_scores.npz')
    offsets=grid['offsets'];choices={'base':0.,**selection['weights']};orders={}
    for arm,alpha in choices.items():orders[arm]=grid['fp' if arm=='base' else arm][ALPHAS.index(alpha)]
    # Control formula is isolated and excluded from selectable real methods.
    placebo,permutation=placebo_scores(pools)
    orders['permuted_isomer']=np.concatenate([fuse(p,placebo[q],'permuted_isomer',selection['weights']['fp_isomer']) for q,p in enumerate(pools)])
    for arm in ARMS:
        orders['solo_'+arm]=np.concatenate([fuse(p,features[arm][offsets[q]:offsets[q+1]],arm,1.) for q,p in enumerate(pools)])
    np.savez_compressed(HERE/'predictions/frozen_selected_rankings.npz',**orders,offsets=offsets,permutation=permutation)
    save(HERE/'predictions/selected_manifest.json',dict(utc=utc(),selection_sha256=sha(HERE/'selection/selection.json'),
        rankings_sha256=sha(HERE/'predictions/frozen_selected_rankings.npz'),real_prediction_query_labels_used=False,
        placebo_formula_used=True,solo_methods_diagnostic_only=True))
    save(HERE/'evaluation/label_join.json',dict(utc=utc(),predictions_manifest_sha256=sha(HERE/'predictions/selected_manifest.json')))
    labels=read(R10/'upload/labels.json');mapping={v['molecule_id']:v for v in labels}
    rows=np.array([q for q,p in enumerate(pools) if mapping[p['molecule_id']]['split']=='confirmation']);assert len(rows)==384
    label_list=[mapping[pools[q]['molecule_id']] for q in rows];rare=rare_mask(label_list)
    groups=np.array([v['scaffold'] for v in label_list]);per={};ranks={};conditional={};summaries={}
    all_metrics={};all_ranks={}
    for arm,order in orders.items():
        values=[];rank_values=[];within=[]
        for q,pool in enumerate(pools):
            lo,hi=offsets[q:q+2];ranking=order[lo:hi];label=mapping[pool['molecule_id']];true=true_position(pool,label)
            value,rank=metric(ranking,true);values.append(value);rank_values.append(rank)
            # Posthoc truth-formula restriction, including absences as zeros.
            same_formula=np.array([i for i in ranking if pool['identities'][i]['formula']==label['formula']],dtype=int)
            if true>=0 and true in same_formula:
                rr=int(np.flatnonzero(same_formula==true)[0])+1
                within.append([1/rr if rr<=25 else 0.,rr==1,rr<=3,rr<=25,1.])
            else:within.append(np.zeros(5))
        values=np.array(values);rank_values=np.array(rank_values);within=np.array(within)
        all_metrics[arm]=values;all_ranks[arm]=rank_values
        per[arm]=values[rows];ranks[arm]=rank_values[rows];conditional[arm]=within[rows]
        summaries[arm]=dict(metrics=summary(per[arm]),all512=summary(values),rare=summary(per[arm][rare]),
            posthoc_truth_formula=summary(within[rows]),alpha=choices.get(arm,selection['weights']['fp_isomer'] if arm=='permuted_isomer' else 1.))
    np.savez_compressed(HERE/'evaluation/per_query.npz',**{a:v for a,v in all_metrics.items()},
        **{a+'_ranks':v for a,v in all_ranks.items()},evaluation_rows=rows)
    np.savez_compressed(HERE/'evaluation/within_formula_per_query.npz',**conditional,rows=rows)
    base=per['base'];comparisons={}
    for arm in orders:
        if arm=='base':continue
        diff=per[arm]-base;ci=bootstrap(diff[:,[0,1,3]],groups)
        comparisons[arm]=dict(metrics={m:dict(delta=float(diff[:,j].mean()),ci95=ci[k].tolist()) for k,(m,j) in enumerate([('mrr25',0),('top1',1),('recall25',3)])},
            corrected_top1=int(((ranks['base']!=1)&(ranks[arm]==1)).sum()),damaged_top1=int(((ranks['base']==1)&(ranks[arm]!=1)).sum()),
            recovered_into25=int(((base[:,3]==0)&(per[arm][:,3]>0)).sum()),lost_from25=int(((base[:,3]>0)&(per[arm][:,3]==0)).sum()))
    winner=selection['winner'];guard=guards(per[winner],base,rare)
    winner_delta=per[winner][:,0]-base[:,0];winner_ci=bootstrap(winner_delta,groups)[0]
    vs_controls={}
    for control in ('mass','acquisition'):
        diff=per[winner][:,0]-per[control][:,0]
        vs_controls[control]=dict(delta_mrr25=float(diff.mean()),ci95=bootstrap(diff,groups)[0].tolist())
    neural=winner in ('fp','fp_mass16','fp_isomer','scratch')
    win_base=winner!='base' and winner_ci[0]>0 and guard['recall25'] and guard['top1'] and guard['rare']
    learned=neural and win_base and all(v['ci95'][0]>0 for v in vs_controls.values())
    changed=permutation[rows]!=rows
    swap=dict(all_queries_changed=int((permutation!=np.arange(len(pools))).sum()),evaluation_queries_changed=int(changed.sum()))
    if changed.any():
        diff=per['fp_isomer'][changed,0]-per['permuted_isomer'][changed,0]
        swap.update(delta_mrr25=float(diff.mean()),ci95=bootstrap(diff,groups[changed])[0].tolist())
    swap['adequate_minimum_support']=int(changed.sum())>=20
    within_comparisons={}
    for arm in ARMS:
        diff=conditional[arm][:,0]-conditional['base'][:,0]
        within_comparisons[arm]=dict(delta_mrr25=float(diff.mean()),ci95=bootstrap(diff,groups)[0].tolist())
    # Original audited R10 external baseline is the invariant comparator.
    old=read(R10/'output/r10_complete.json')['metrics']['baseline']
    assert abs(base[:,0].mean()-old['mrr25'])<1e-12
    assert int(base[:,1].sum())==132 and int(base[:,3].sum())==251
    decision='POSITIVE_NEURAL_INCREMENT_OBSERVED_EXTERNAL' if learned else 'POSITIVE_CONTROL_ONLY_OBSERVED_EXTERNAL' if win_base else 'INCREMENT_NOT_ESTABLISHED'
    result=dict(status=decision+'_PENDING_AUDIT',utc=utc(),winner=winner,weights=selection['weights'],
        evaluation_queries=384,observed_development=True,independent_confirmation=False,
        summaries=summaries,vs_baseline=comparisons,winner_delta=dict(delta=float(winner_delta.mean()),ci95=winner_ci.tolist()),
        winner_vs_controls=vs_controls,guards=guard,improves_over_base=bool(win_base),learned_increment_established=bool(learned),
        placebo=swap,within_formula_diagnostic=within_comparisons,selection_sha256=sha(HERE/'selection/selection.json'),
        pool_recall=int(base[:,4].sum()),answer_not_in_pool=int((base[:,4]==0).sum()),
        baseline_R10_reproduced=True,source_baseline_integrity='DEGRADED_ICE_GL_CANDIDATE_SUPPORT',
        energy_unknown=True,timsTOF_transfer_not_measured=True,public_0480_not_evaluated=True,submission=False)
    save(HERE/'evaluation/results.json',result)
    save(HERE/'RESULTS.json',result)
    state(result['status'],active_process=False,completed_utc=utc(),results_sha256=sha(HERE/'RESULTS.json'))
    log('EVALUATED',status=result['status'],winner=winner,delta=result['winner_delta'],learned=bool(learned))

if __name__=='__main__':
    selected=select();evaluate(selected)
