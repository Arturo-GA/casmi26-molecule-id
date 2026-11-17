"""Frozen-score evaluation; this is the only model-side reader of heldout labels."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import time
CPU0=time.process_time()
import argparse,threading,sys
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from pathlib import Path
import numpy as np
from common import HERE,DATA,SEED,ARMS,sha,read,save,controls,limits_module

RUN=Path(__file__).resolve().parent

def metrics(scores,truth,k=5):
    """Expected hit, precision and literal recall under neutral boundary ties."""
    scores=np.asarray(scores);truth=np.asarray(truth,bool)
    assert scores.ndim==truth.ndim==1 and len(scores)==len(truth)>=k and np.isfinite(scores).all()
    positives=int(truth.sum());assert positives>0
    boundary=np.partition(scores,len(scores)-k)[len(scores)-k]
    above=scores>boundary;tied=scores==boundary;slots=k-int(above.sum())
    p=int(truth[tied].sum());t=int(tied.sum());before=int(truth[above].sum())
    assert 0<slots<=t
    expected=before+slots*p/t
    if before:hit=1.
    elif slots>t-p:hit=1.
    else:
        no_positive=1.
        for j in range(slots):no_positive*=(t-p-j)/(t-j)
        hit=1.-no_positive
    return np.asarray([hit,expected/k,expected/positives],float)
def tests():
    assert np.allclose(metrics([1.,1.],[True,False],k=1),[.5,.5,.5])
    assert np.allclose(metrics([1.,1.,1.],[True,False,False],k=2),[2/3,1/3,2/3])
    assert np.allclose(metrics([2.,1.,1.],[True,False,True],k=2),[1.,.75,.75])
    return True
def intervals(values,components):
    unique=np.unique(components);group_sums=np.stack([values[components==c].sum(0) for c in unique]);counts=np.asarray([np.sum(components==c) for c in unique])
    rng=np.random.default_rng(SEED);out=np.empty((1000,)+values.shape[1:])
    for b in range(1000):
        chosen=rng.integers(len(unique),size=len(unique));out[b]=group_sums[chosen].sum(0)/counts[chosen].sum()
    return np.quantile(out,[.025,.975],axis=0).tolist()
def main(bundle):
    tests();control=controls();assert not (RUN/'EVALUATION_FREEZE.json').exists()
    pre=read(HERE/'PREFLIGHT_SUMMARY.json');training=read(RUN/'TRAIN_SUMMARY.json');frozen=read(RUN/'TRAIN_FREEZE.json');scores_frozen=read(RUN/'SCORES_FREEZE.json')
    assert training['status']=='COMPLETE_ALL_ARMS_AND_SCORES' and training['heldout_labels_opened'] is False
    assert training['gpu_wall_seconds']<=1800 and sha(__file__)==frozen['evaluator_sha256']
    assert sha(RUN/'TRAIN_FREEZE.json')==training['train_freeze_sha256']==scores_frozen['train_freeze_sha256']
    assert sha(HERE/'PREFLIGHT_SUMMARY.json')==frozen['preflight_summary_sha256']
    for name,digest in scores_frozen['files'].items():assert sha(DATA/name)==digest
    assert sha(DATA/'bank_q.npy')==scores_frozen['bank_q_sha256'] and sha(DATA/'bank_r.npy')==scores_frozen['bank_r_sha256']
    manifest=read(bundle/'bundle_manifest.json');assert sha(bundle/'bundle_manifest.json')==frozen['bundle_manifest_sha256']
    for name in ('eval_labels.npz','identity_metadata.npz'):assert sha(bundle/name)==manifest['files'][name]['sha256']
    allowance=min(60.,600.-float(pre['cpu_seconds'])-5.)
    assert allowance>=10
    done=threading.Event()
    def watchdog():
        while not done.wait(.1):
            if time.process_time()-CPU0>=allowance:
                save(RUN/'EVALUATION_WATCHDOG.json',{'status':'INCOMPLETE','cpu_seconds':time.process_time()-CPU0,'allowed_cpu_seconds':allowance});os._exit(124)
    threading.Thread(target=watchdog,daemon=True).start()
    save(RUN/'EVALUATION_FREEZE.json',{'code_sha256':sha(__file__),'before_heldout_labels':True,'scores_freeze_sha256':sha(RUN/'SCORES_FREEZE.json'),
         'eval_labels_sha256':sha(bundle/'eval_labels.npz'),'prior_preflight_cpu_seconds':pre['cpu_seconds'],'evaluation_cpu_cap':allowance,'controls':control})
    with np.load(bundle/'eval_labels.npz',allow_pickle=False) as z:positive_pairs=z['positive_pairs']
    with np.load(bundle/'identity_metadata.npz',allow_pickle=False) as z:components=z['component'];split=z['split'];role=z['role'];queries=np.sort(z['evaluation_queries'])
    assert all(split[a]==split[b]==1 and components[a]==components[b] and a!=b for a,b in positive_pairs)
    positives={tuple(sorted(map(int,p))) for p in positive_pairs};assert len(positives)==len(positive_pairs)
    bankq=np.load(DATA/'bank_q.npy',mmap_mode='r',allow_pickle=False);bankr=np.load(DATA/'bank_r.npy',mmap_mode='r',allow_pickle=False)
    assert np.array_equal(np.unique(bankq),queries) and (role[bankq]==2).all() and (role[bankr]==1).all()
    truth=np.fromiter((tuple(sorted((int(a),int(b)))) in positives for a,b in zip(bankq,bankr)),dtype=bool,count=len(bankq))
    scorearrays=[np.load(DATA/(arm+'_scores.npy'),mmap_mode='r',allow_pickle=False) for arm in ARMS]
    adductarrays=[np.load(DATA/(arm+'_by_adduct.npy'),mmap_mode='r',allow_pickle=False) for arm in ARMS]
    adcounts=np.load(DATA/'bank_adduct_view_counts.npy',mmap_mode='r',allow_pickle=False)
    assert all(a.shape==(len(bankq),) and np.isfinite(a).all() for a in scorearrays)
    assert all(a.shape==(len(bankq),7) and np.array_equal(np.isfinite(a),adcounts>0) for a in adductarrays)
    values=np.empty((len(queries),len(ARMS),3),float);candidate_counts=[];positive_counts=[];strata={}
    for j,q in enumerate(queries):
        start=np.searchsorted(bankq,q,'left');stop=np.searchsorted(bankq,q,'right');y=truth[start:stop]
        assert y.sum()>=1 and (~y).sum()>=25
        candidate_counts.append(len(y));positive_counts.append(int(y.sum()))
        for a in range(len(ARMS)):values[j,a]=metrics(scorearrays[a][start:stop],y)
    for adduct in range(7):
        advalues=[];used=[]
        for q in queries:
            start=np.searchsorted(bankq,q,'left');stop=np.searchsorted(bankq,q,'right');keep=adcounts[start:stop,adduct]>0;y=truth[start:stop][keep]
            if len(y)<5 or not y.any():continue
            advalues.append([metrics(adductarrays[a][start:stop,adduct][keep],y) for a in range(len(ARMS))]);used.append(int(q))
        strata[str(adduct)]={'evaluated_queries':len(used),'primary_queries':len(queries),'conditional_on_five_candidates_and_positive':True,
                            'means':np.mean(advalues,axis=0).tolist() if used else None,'independent_replication':False}
    # Persist all query metrics before interpreting the predeclared gate.
    np.savez(DATA/'query_metrics.npz',query=queries,component=components[queries],metrics=values,candidate_count=np.asarray(candidate_counts),positive_count=np.asarray(positive_counts),arms=np.asarray(ARMS))
    means=values.mean(0);comparison={};passed=True
    for a,arm in enumerate(ARMS[1:],start=1):
        difference=values[:,0]-values[:,a];rescues=(values[:,0,0]==1)&(values[:,a,0]==0);losses=(values[:,0,0]==0)&(values[:,a,0]==1)
        c={'hit_at5_gain':float(difference[:,0].mean()),'precision_at5_gain':float(difference[:,1].mean()),'literal_recall_at5_gain':float(difference[:,2].mean()),
           'net_expected_successful_queries':float(difference[:,0].sum()),'strict_rescues':int(rescues.sum()),'strict_losses':int(losses.sum()),
           'strict_rescue_components':len(np.unique(components[queries][rescues])),'paired_component_bootstrap95':intervals(difference,components[queries])}
        c['gate_pass']=c['hit_at5_gain']>=.10 and c['precision_at5_gain']>=.05 and c['net_expected_successful_queries']>=10 and c['strict_rescues']>=10 and c['strict_rescue_components']>=4
        passed=passed and c['gate_pass'];comparison[arm]=c
    summary={'status':'COMPLETE','signal_gate_pass':bool(passed),'decision':'PASS_DEVELOPMENT_RELATION_SIGNAL' if passed else 'NO_PASS',
             'scope':'Conditional public-development retrieval with an editable anchor known available; not CASMI, B*, or generation validation',
             'query_count':len(queries),'components':len(np.unique(components[queries])),'complete_bank_pairs':len(bankq),
             'total_heldout_queries':int(np.sum((split==1)&(role==2))),'total_heldout_anchors':int(np.sum((split==1)&(role==1))),
             'candidate_count_min':min(candidate_counts),'candidate_count_max':max(candidate_counts),'metric_order':['hit_at5','precision_at5','literal_recall_at5'],
             'arms':{arm:{'means':means[a].tolist()} for a,arm in enumerate(ARMS)},'component_bootstrap95':intervals(values,components[queries]),
             'comparisons':comparison,'adduct_diagnostics':strata,'adduct_order':manifest['adduct_order'],'neutral_ties':True,
             'bootstrap_replicates':1000,'bootstrap_seed':SEED,'bootstrap_intervals_descriptive_only':True,'heldout_labels_used_for_fit':False,
             'private_metrics_sha256':sha(DATA/'query_metrics.npz'),'evaluation_freeze_sha256':sha(RUN/'EVALUATION_FREEZE.json'),
             'cpu_seconds':time.process_time()-CPU0,'cpu_with_preflight':float(pre['cpu_seconds'])+time.process_time()-CPU0,'memory':limits_module().memory()}
    save(RUN/'EVALUATION_SUMMARY.json',summary);done.set();print(summary['decision'],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',required=True);args=parser.parse_args();main(Path(args.bundle))
