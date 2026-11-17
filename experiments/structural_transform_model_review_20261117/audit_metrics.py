"""Independent frozen-score arithmetic; no producer metric import or chemistry."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import time
CPU0=time.process_time()
import hashlib,itertools,json,math,sys,threading
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
MODEL=ROOT/'experiments/structural_transform_model_20261117'; RUN=MODEL/'attempt02'; DATA=MODEL/'data'
BUNDLE=ROOT/'experiments/structural_transform_multiadduct_20261117/data/bundle'
ARMS=('FULL','MASS_ACQUISITION','ASSOCIATION_CONTROL','COSINE_1TO1')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(65536),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def close(a,b): assert np.allclose(a,b,rtol=0,atol=2e-13), 'Aggregate/metric mismatch'

def calc(s,y,k=5):
    s=np.asarray(s); y=np.asarray(y,dtype=bool)
    assert s.ndim==y.ndim==1 and len(s)==len(y)>=k and np.isfinite(s).all() and y.any()
    order=np.argsort(-s,kind='stable'); cutoff=s[order[k-1]]
    fixed=y[s>cutoff]; tied=y[s==cutoff]; n=len(tied); p=int(tied.sum()); slots=k-len(fixed)
    successes=float(fixed.sum())+slots*p/n
    miss=0. if fixed.any() or n-p<slots else math.comb(n-p,slots)/math.comb(n,slots)
    return np.array([1.-miss,successes/k,successes/int(y.sum())])

def toys():
    cases=[([1,1],[1,0],1),([1,1,1],[1,0,0],2),([2,1,1],[1,0,1],2),
           ([2,1,1,1,0],[0,1,1,0,1],3),([0]*8,[1,1,0,0,0,0,0,0],5)]
    for s,y,k in cases:
        s=np.array(s);y=np.array(y,bool); cutoff=np.sort(s)[-k]
        above=np.flatnonzero(s>cutoff);boundary=np.flatnonzero(s==cutoff);out=[]
        for chosen in itertools.combinations(boundary,k-len(above)):
            n=int(y[np.r_[above,chosen].astype(int)].sum())
            out.append((float(n>0),n/k,n/int(y.sum())))
        close(calc(s,y,k),np.mean(out,axis=0))
    return len(cases)

def bootstrap(values,components):
    groups=np.unique(components);rng=np.random.default_rng(20261117)
    totals=np.stack([values[components==g].sum(0) for g in groups]);sizes=np.array([(components==g).sum() for g in groups])
    draws=rng.integers(0,len(groups),size=(1000,len(groups)))
    weights=np.stack([np.bincount(row,minlength=len(groups)) for row in draws])
    flat=totals.reshape(len(groups),-1)
    result=(weights@flat)/(weights@sizes)[:,None]
    return np.quantile(result.reshape((1000,)+values.shape[1:]),[.025,.975],axis=0)

def main():
    assert not (HERE/'FREEZE.json').exists()
    sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
    limits.MEMORY_LIMIT=1024**3;controls=limits.resource_limits()
    stop=threading.Event()
    def watch():
        while not stop.wait(.1):
            if time.process_time()-CPU0>=55: os._exit(124)
    threading.Thread(target=watch,daemon=True).start()
    ntests=toys()
    files={'summary':RUN/'EVALUATION_SUMMARY.json','eval_freeze':RUN/'EVALUATION_FREEZE.json',
           'train_summary':RUN/'TRAIN_SUMMARY.json','train_freeze':RUN/'TRAIN_FREEZE.json',
           'scores_freeze':RUN/'SCORES_FREEZE.json','preflight':MODEL/'PREFLIGHT_SUMMARY.json',
           'manifest':BUNDLE/'bundle_manifest.json','labels':BUNDLE/'eval_labels.npz',
           'identity_metadata':BUNDLE/'identity_metadata.npz','query_metrics':DATA/'query_metrics.npz',
           'bank_q':DATA/'bank_q.npy','bank_r':DATA/'bank_r.npy','adcounts':DATA/'bank_adduct_view_counts.npy'}
    expected=read(files['summary']);ef=read(files['eval_freeze']);ts=read(files['train_summary']);tf=read(files['train_freeze']);sf=read(files['scores_freeze']);mf=read(files['manifest'])
    assert expected['status']=='COMPLETE' and ts['status']=='COMPLETE_ALL_ARMS_AND_SCORES'
    assert not ts['heldout_labels_opened'] and not sf['heldout_labels_opened'] and ef['before_heldout_labels']
    assert sha(files['eval_freeze'])==expected['evaluation_freeze_sha256']
    assert sha(files['scores_freeze'])==ef['scores_freeze_sha256']
    assert sha(files['train_freeze'])==ts['train_freeze_sha256']==sf['train_freeze_sha256']
    assert sha(files['preflight'])==tf['preflight_summary_sha256']
    assert sha(files['manifest'])==tf['bundle_manifest_sha256']
    assert sha(RUN/'evaluate.py')==tf['evaluator_sha256']==ef['code_sha256']
    for name,field in [('MODEL_PROTOCOL.txt','protocol_sha256'),('model.py','model_sha256'),('common.py','common_sha256')]:
        assert sha(MODEL/name)==tf[field]
    assert sha(RUN/'train.py')==tf['trainer_sha256']
    assert sha(RUN/'TECHNICAL_AMENDMENT.json')==tf['technical_amendment_sha256']
    assert ts['prior_gpu_wall_upper_seconds']==tf['prior_gpu_wall_upper_seconds']==39.
    assert ts['gpu_wall_seconds']<=tf['gpu_wall_cap_seconds']==1800.
    assert len({v['pair_view_exposure_sha256'] for v in ts['arms'].values()})==1
    assert all(v['steps']==2000 for v in ts['arms'].values())
    for name,digest in sf['files'].items():
        assert Path(name).name==name
        files[name]=DATA/name;assert sha(files[name])==digest
    assert sha(files['bank_q'])==sf['bank_q_sha256'] and sha(files['bank_r'])==sf['bank_r_sha256']
    assert sha(files['query_metrics'])==expected['private_metrics_sha256']
    for name in ('eval_labels.npz','identity_metadata.npz'):assert sha(BUNDLE/name)==mf['files'][name]['sha256']
    assert sha(files['labels'])==ef['eval_labels_sha256']
    pins={k:sha(v) for k,v in files.items()}
    save(HERE/'FREEZE.json',{'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'code_sha256':sha(__file__),
        'input_hashes':pins,'before_private_score_label_values':True,'producer_labels_already_opened':True,
        'controls':controls,'cpu_cap':60,'prior_cpu_seconds':expected['cpu_with_preflight'],'toy_cases':ntests})
    with np.load(files['identity_metadata'],allow_pickle=False) as z:
        comp=z['component'];split=z['split'];role=z['role'];queries=np.sort(z['evaluation_queries'])
    with np.load(files['labels'],allow_pickle=False) as z: pair=z['positive_pairs']
    assert pair.ndim==2 and pair.shape[1]==2 and len(pair)==435
    positives={tuple(sorted(map(int,p))) for p in pair};assert len(positives)==len(pair)
    assert np.all(split[pair]==1) and np.all(comp[pair[:,0]]==comp[pair[:,1]])
    q=np.load(files['bank_q'],allow_pickle=False);r=np.load(files['bank_r'],allow_pickle=False)
    assert q.shape==r.shape and len(q)==160972 and np.array_equal(np.unique(q),queries)
    assert len(queries)==186 and len(np.unique(comp[queries]))==145
    assert np.all(role[q]==2) and np.all(role[r]==1) and np.all(split[q]==1) and np.all(split[r]==1)
    assert np.array_equal(np.lexsort((r,q)),np.arange(len(q)))
    assert np.all((q[1:]!=q[:-1])|(r[1:]!=r[:-1]))
    y=np.fromiter((tuple(sorted((int(a),int(b)))) in positives for a,b in zip(q,r)),bool,len(q))
    scores=[np.load(DATA/(a+'_scores.npy'),allow_pickle=False) for a in ARMS]
    ads=[np.load(DATA/(a+'_by_adduct.npy'),allow_pickle=False) for a in ARMS]
    counts=np.load(files['adcounts'],allow_pickle=False)
    assert all(s.shape==q.shape and np.isfinite(s).all() for s in scores)
    assert counts.shape==(len(q),7) and np.all(counts>=0)
    assert all(s.shape==counts.shape and np.array_equal(np.isfinite(s),counts>0) for s in ads)
    values=[];nc=[];np_=[];ties=[0]*4;strata=[[] for _ in range(7)]
    for query in queries:
        loc=np.flatnonzero(q==query);truth=y[loc]
        assert truth.any() and (~truth).sum()>=25
        nc.append(len(loc));np_.append(int(truth.sum()));values.append([calc(s[loc],truth) for s in scores])
        for a,s in enumerate(scores):
            cutoff=np.sort(s[loc])[-5]
            ties[a]+=int(np.sum(s[loc]==cutoff)>1)
        for ad in range(7):
            active=loc[counts[loc,ad]>0]
            if len(active)>=5 and y[active].any():strata[ad].append([calc(s[active,ad],y[active]) for s in ads])
    values=np.asarray(values);components=comp[queries];means=values.mean(0)
    with np.load(files['query_metrics'],allow_pickle=False) as z:
        assert np.array_equal(z['query'],queries) and np.array_equal(z['component'],components)
        assert z['arms'].tolist()==list(ARMS) and z['candidate_count'].tolist()==nc and z['positive_count'].tolist()==np_
        close(z['metrics'],values)
    for a,arm in enumerate(ARMS):close(means[a],expected['arms'][arm]['means'])
    close(bootstrap(values,components),expected['component_bootstrap95'])
    comparisons={}
    for a,arm in enumerate(ARMS[1:],1):
        delta=values[:,0]-values[:,a];gain=delta.mean(0)
        rescued=(values[:,0,0]==1)&(values[:,a,0]==0);lost=(values[:,0,0]==0)&(values[:,a,0]==1)
        nresc=int(rescued.sum());nloss=int(lost.sum());groups=len(np.unique(components[rescued]));net=float(delta[:,0].sum())
        gate=bool(gain[0]>=.10 and gain[1]>=.05 and net>=10 and nresc>=10 and groups>=4)
        e=expected['comparisons'][arm]
        close(gain,[e['hit_at5_gain'],e['precision_at5_gain'],e['literal_recall_at5_gain']])
        close(bootstrap(delta,components),e['paired_component_bootstrap95'])
        assert (nresc,nloss,groups,net,gate)==(e['strict_rescues'],e['strict_losses'],e['strict_rescue_components'],e['net_expected_successful_queries'],e['gate_pass'])
        comparisons[arm]={'gain':gain.tolist(),'rescues':nresc,'losses':nloss,'rescue_components':groups,'net_expected_hits':net,'gate':gate}
    for ad,rows in enumerate(strata):
        e=expected['adduct_diagnostics'][str(ad)];assert len(rows)==e['evaluated_queries'] and not e['independent_replication']
        if rows:close(np.mean(rows,axis=0),e['means'])
        else:assert e['means'] is None
    gate=all(c['gate'] for c in comparisons.values())
    assert gate==expected['signal_gate_pass'] and expected['decision']==('PASS_DEVELOPMENT_RELATION_SIGNAL' if gate else 'NO_PASS')
    assert expected['query_count']==len(queries) and expected['components']==len(np.unique(components))
    assert expected['candidate_count_min']==min(nc) and expected['candidate_count_max']==max(nc)
    assert expected['total_heldout_queries']==int(np.sum((split==1)&(role==2)))==5031
    assert expected['total_heldout_anchors']==int(np.sum((split==1)&(role==1)))==5304
    for name,p in files.items():assert sha(p)==pins[name]
    elapsed=time.process_time()-CPU0; assert elapsed<60 and elapsed+expected['cpu_with_preflight']+1<600
    result={'status':'PASS_INDEPENDENT_FROZEN_METRIC_AUDIT','signal_gate_pass':gate,'decision':expected['decision'],
        'queries':len(queries),'components':len(np.unique(components)),'bank_pairs':len(q),
        'expected_hits':dict(zip(ARMS,values[:,:,0].sum(0).tolist())),
        'means':dict(zip(ARMS,means.tolist())),'comparisons':comparisons,
        'boundary_tie_queries':dict(zip(ARMS,ties)),'adduct_query_counts':[len(x) for x in strata],
        'bootstrap_reproduced':True,'toy_enumeration_cases':ntests,'cpu_seconds':elapsed,
        'prior_cpu_seconds':expected['cpu_with_preflight'],'cpu_total_with_one_second_reserve':elapsed+expected['cpu_with_preflight']+1,
        'memory':limits.memory(),'freeze_sha256':sha(HERE/'FREEZE.json'),'chemistry_or_training_calls':0,
        'gpu_used':False,'cloud_usd':0,'scope':'186 conditional queries, not full 5031, CASMI, B*, or structure generation'}
    save(HERE/'VALIDATION.json',result);stop.set();print(json.dumps(result),flush=True)

if __name__=='__main__':main()
