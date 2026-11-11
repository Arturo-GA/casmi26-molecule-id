"""Choose weights on development only, then freeze ALL predictions before unblinding."""
from ranking import *
from datetime import datetime,timezone
assert not (HERE/'freeze.json').exists(),'Do not overwrite frozen predictions'
assert read(HERE/'frozen_run.json')['status']=='COMPLETE'
ret=read(HERE/'retrieval.json');exact=read(HERE/'exact_scores.json');cat=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');keys={m['smiles']:m['key'] for m in cat}
arms={};audits={}
for arm in ('original','expanded'):arms[arm],audits[arm]=load_arm(arm,ret,exact)
save(HERE/'score_alignment_audit.json',audits)
dev=read(HERE/'sealed/development_answers.json');assert len(dev)==100
def metric(arm,score_fn):
    mrr=[];acc=[];acc3=[]
    for mid,ans in dev.items():
        r=arms[arm][mid];scores=score_fn(r);ix=ordered(r['smiles'],scores,mid)[:25]
        rank=next((j+1 for j,i in enumerate(ix) if keys[r['smiles'][i]]==ans['key']),None)
        mrr.append(1/rank if rank else 0);acc.append(rank==1);acc3.append(rank is not None and rank<=3)
    return dict(mrr25=float(np.mean(mrr)),top1=sum(acc),top3=sum(acc3),n=100)
alpha_rows=[dict(alpha=x,**metric('expanded',lambda r,x=x:blend(r['coverage'],r['exact'],x))) for x in CFG['ranking']['alpha_grid']]
alpha=min(alpha_rows,key=lambda r:(-r['mrr25'],r['alpha']))['alpha']
weight_rows=[dict(weight=x,**metric('expanded',lambda r,x=x:fuse(r['neural'][0],blend(r['coverage'],r['exact'],alpha),x))) for x in CFG['ranking']['rrf_weights']]
weight=min(weight_rows,key=lambda r:(-r['mrr25'],r['weight']))['weight']
cal=dict(development_n=100,alpha=alpha,rrf_weight=weight,alpha_grid_results=alpha_rows,rrf_grid_results=weight_rows,
    original_coverage=metric('original',lambda r:r['coverage']),expanded_coverage=metric('expanded',lambda r:r['coverage']),original_R13=metric('original',lambda r:r['neural'][0]),
    confirmation_labels_read=False,policy=read(HERE/'retrieval_choice.json')['chosen'],utc=datetime.now(timezone.utc).isoformat())
save(HERE/'calibration.json',cal)
pred={}
for mid in read(HERE/'inputs/query_ids.json'):
    pred[mid]={}
    for arm,r in arms.items():
        for name,ranking in rankings_for(mid,r[mid],alpha,weight).items():pred[mid][arm+'_'+name]=ranking
assert len(pred)==300
for mid,methods in pred.items():
    for name,ranking in methods.items():
        arm=name.split('_')[0];assert len(ranking)==len(set(ranking)) and len(ranking)<=25 and set(ranking)<=set(arms[arm][mid]['smiles'])
save(HERE/'frozen_predictions.json',pred)
files=['PROTOCOL.txt','technical_config.json','preparation_audit.json','retrieval_choice.json','retrieval.json','exact_scores.json','calibration.json','frozen_predictions.json','mechanism_tests.json','runtime_derivation.json','score_alignment_audit.json','frozen_run.json']
files.extend(str(p.relative_to(HERE)) for p in HERE.glob('*.py'))
for arm in arms:
    for name in ('inference_audit.json','packing_audit.json','frozen_scores.npz','r10_features/physical_audit.json','r10_features/physical.npz','r10_features/arrays.npz','r10_features/one_hits.npy','r10_features/two_hits.npy','r10_features/molecules.json','r10_features/panel.json'):files.append(arm+'/'+name)
freeze=dict(status='FROZEN_BEFORE_CONFIRMATION',utc=datetime.now(timezone.utc).isoformat(),development_n=100,confirmation_n=200,all_rankings_for_300_queries_fixed=True,
    confirmation_labels_read=False,alpha=alpha,rrf_weight=weight,hashes={p:sha(HERE/p) for p in sorted(set(files))},confirmation_answers_sha256=sha(HERE/'sealed/confirmation_answers.json'))
save(HERE/'freeze.json',freeze);print(json.dumps(cal,indent=2));print('ALL RANKINGS FROZEN',freeze['utc'])
