"""Retrospective evaluation only AFTER feature/ranking freeze. No weight selection."""
from common import *
import collections, re, time

def main():
    start=time.monotonic();freeze=read(HERE/'results/predictions_freeze.json')
    assert freeze['status']=='FROZEN_RETROSPECTIVE_DIAGNOSTICS'
    for rel,digest in freeze['hashes'].items():assert sha(HERE/rel)==digest,rel
    assert not (HERE/'results/evaluation.json').exists()
    save(HERE/'results/evaluation_event.json',dict(utc=utc(),retrospective=True,freeze_sha256=sha(HERE/'results/predictions_freeze.json'),evaluation_code_sha256=sha(Path(__file__))))
    r20=ROOT/'experiments/r20_individual_blind200';r10=ROOT/'experiments/r10_r8_confirmation_0479_gpu'
    answers={};r20answers=read(r20/'sealed/answer_key.json')
    for mid,a in r20answers.items():answers['R20:'+mid]=dict(a,panel='R20',historical_split='observed')
    for split in ('calibration','confirmation'):
        for a in read(r10/f'upload/{split}_labels.json'):
            rare=bool(set(re.findall(r'[A-Z][a-z]?',a['formula']))&{'P','B','Si','Se','I'})
            answers['R10:'+a['molecule_id']]=dict(a,panel='R10',source='external_GNPS',rare=rare,historical_split=split)
    molecules=read(HERE/'inputs/molecules.json');index=read(HERE/'results/rankings_index.json')
    # Reuse already audited public candidate identity maps; these are not query labels.
    catalog=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');catkeys={m['smiles']:m['key'] for m in catalog}
    r10keys=read(r10/'post_run_candidate_keys.json');keys=[]
    for m in molecules:
        s=m['smiles']
        if s in catkeys and s in r10keys:assert catkeys[s]==r10keys[s]
        keys.append(r10keys[s] if s in r10keys else catkeys[s])
    with np.load(HERE/'results/rankings.npz') as z:pred=z['predictions'];methods=z['methods'].tolist()
    assert pred.shape==(912,37,25)
    rr=np.zeros((len(index),len(methods)));rows=[];identity_checks=0
    for i,r in enumerate(index):
        a=answers[r['query_id']];true=a['key'];base=[c for c in pred[i,0] if c>=0]
        for j,method in enumerate(methods):
            pp=[int(c) for c in pred[i,j] if c>=0];assert sorted(pp)==sorted(base)
            ks=[keys[c] for c in pp];assert len(ks)==len(set(ks))
            rank=next((k+1 for k,key in enumerate(ks) if key==true),None)
            rr[i,j]=1/rank if rank else 0;identity_checks+=1
        rows.append(dict(query_id=r['query_id'],arm=r['arm'],source=a['source'],rare=a['rare'],historical_split=a['historical_split'],scaffold=a['scaffold'],formula=a['formula'],base_correct=rr[i,0]==1,truth_in_list=rr[i,0]>0,protected=r['protected'],unsupported_candidates=r['candidates']-r['supported'],base_top_formula=molecules[base[0]]['formula'] if base else None))
    np.testing.assert_array_equal(rr>0,np.tile(rr[:,0:1]>0,(1,len(methods))))
    def metrics(ix):
        v=rr[ix];n=len(ix)
        return {m:dict(n=n,top1=int((v[:,j]==1).sum()),top3=int((v[:,j]>=1/3).sum()),recall25=int((v[:,j]>0).sum()),mrr25=float(v[:,j].mean()),corrected_vs_base=int(((v[:,j]==1)&(v[:,0]!=1)).sum()),damaged_vs_base=int(((v[:,j]!=1)&(v[:,0]==1)).sum()),improved_ranks=int((v[:,j]>v[:,0]).sum()),worsened_ranks=int((v[:,j]<v[:,0]).sum())) for j,m in enumerate(methods)}
    def contrast(ix,method,other):
        a=methods.index(method);b=methods.index(other);delta=rr[ix,a]-rr[ix,b]
        groups=[rows[i]['scaffold'] for i in ix];unique,inv=np.unique(groups,return_inverse=True);sizes=np.bincount(inv);sums=np.bincount(inv,weights=delta);rng=np.random.default_rng(21091)
        draws=rng.integers(0,len(unique),(5000,len(unique)));samples=sums[draws].sum(1)/sizes[draws].sum(1)
        return dict(delta_mrr25=float(delta.mean()),exploratory_scaffold_ci95=np.quantile(samples,[.025,.975]).tolist(),n=len(ix),scaffolds=len(unique),not_independent_confirmation=True)
    panels={}
    for panel,ix in [('R20_original',[i for i,r in enumerate(rows) if r['arm']=='original']),('R20_expanded',[i for i,r in enumerate(rows) if r['arm']=='expanded']),('R10_calibration_observed',[i for i,r in enumerate(rows) if r['historical_split']=='calibration']),('R10_confirmation_now_observed',[i for i,r in enumerate(rows) if r['historical_split']=='confirmation'])]:
        contrasts={}
        for other in ('base','coverage@0.20','quality@0.20','scrambled_graph@0.20','within_formula_shuffle@0.20'):
            contrasts['connected@0.20_minus_'+other]=contrast(ix,'connected@0.20',other)
        for other in ('coverage@1.00','quality@1.00','scrambled_graph@1.00','within_formula_shuffle@1.00'):
            contrasts['connected@1.00_minus_'+other]=contrast(ix,'connected@1.00',other)
        subsets={}
        for label,field in [('source','source'),('rare','rare')]:
            for value in sorted({str(rows[i][field]) for i in ix}):
                selected=[i for i in ix if str(rows[i][field])==value];subsets[label+':'+value]=metrics(selected)
        wrong_same=[i for i in ix if not rows[i]['base_correct'] and rows[i]['base_top_formula']==rows[i]['formula']]
        if wrong_same:subsets['base_wrong_same_formula']=metrics(wrong_same)
        panels[panel]=dict(metrics=metrics(ix),contrasts=contrasts,subsets=subsets)
    # Reproduce historical baseline metrics before interpreting new features.
    assert panels['R20_original']['metrics']['base']['top1']==137
    assert panels['R20_expanded']['metrics']['base']['top1']==121
    prior=read(r10/'output/r10_metrics.json')['metrics']['baseline']
    assert abs(panels['R10_confirmation_now_observed']['metrics']['base']['mrr25']-prior['mrr25'])<1e-12
    assert panels['R10_confirmation_now_observed']['metrics']['base']['top1']==132
    changes=[]
    inspected=('connected@0.20','connected@1.00','coverage@1.00','quality@1.00','scrambled_graph@1.00','within_formula_shuffle@1.00','connected_mass@0.20')
    for i,r in enumerate(rows):
        vals={name:dict(rank=(int(round(1/rr[i,methods.index(name)])) if rr[i,methods.index(name)] else None),top1_candidate=int(pred[i,methods.index(name),0])) for name in ('base',*inspected)}
        if rr[i,methods.index('connected@0.20')]!=rr[i,0] or r['query_id'] in ('R20:X173','R20:X174','R20:X066'):
            changes.append(dict(**r,methods=vals))
    feature_diag=read(HERE/'results/feature_diagnostics.json')
    with np.load(HERE/'results/features.npz') as z:features=z['features'];control=z['control']
    summary=dict(unsupported_unique=sum(not m['supported'] for m in molecules),query_candidate_rows=len(features),rows_with_assignment_truncation=int((features[:,8]>0).sum()),rows_with_window_truncation=int((features[:,9]>0).sum()),mean_intensity_assignment_truncated=float(features[:,8].mean()),max_intensity_window_truncated=float(features[:,9].max()),rows_connectivity_changed_by_control=int(np.any(np.abs(features[:,2:4]-control[:,2:4])>1e-12,axis=1).sum()),queries_comparable_views=sum(r['comparable_views']>0 for r in feature_diag['queries']),rows_unsupported=sum(not molecules[c]['supported'] for c in np.load(HERE/'results/features.npz')['pair_c']))
    result=dict(status='RETROSPECTIVE_PILOT_EVALUATED_NOT_CONFIRMATION',utc=utc(),panels=panels,feature_diagnostics=summary,ranking_identity_checks=identity_checks,all_candidate_lists_preserved=True,baseline_metrics_reproduced=True,primary_fixed_before_run=freeze['primary'],adopt=False,selected_weights=None,changes=changes,seconds=time.monotonic()-start,
        evidence_pins={str(p.relative_to(ROOT)):sha(p) for p in [r20/'sealed/answer_key.json',r20/'audit.json',r20/'evaluation.json',r10/'upload/calibration_labels.json',r10/'upload/confirmation_labels.json',r10/'post_run_candidate_keys.json',ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json']})
    save(HERE/'results/evaluation.json',result)
    save(HERE/'results/metric_rows.json',rows);np.savez_compressed(HERE/'results/metric_arrays.npz',rr=rr,methods=methods)
    for panel,p in panels.items():
        print(panel,flush=True)
        for method in ('base','connected@0.20','coverage@0.20','scrambled_graph@0.20','within_formula_shuffle@0.20','connected@1.00','coverage@1.00','scrambled_graph@1.00'):
            m=p['metrics'][method];print(method,round(m['mrr25'],6),m['top1'],'corrected',m['corrected_vs_base'],'damaged',m['damaged_vs_base'],flush=True)
    print('Feature diagnostics',json.dumps(summary),flush=True)

if __name__=='__main__':main()
