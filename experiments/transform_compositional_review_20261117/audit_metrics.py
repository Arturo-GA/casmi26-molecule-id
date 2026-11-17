"""Independent sealed-product arithmetic, without RDKit or producer metric imports."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import time
CPU0=time.process_time()
import collections,hashlib,json,re,sys,threading
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
GEN=ROOT/'experiments/transform_compositional_generator_20261117'
EVAL=ROOT/'experiments/transform_compositional_evaluation_20261117'
TS=ROOT/'experiments/structural_transform_multiadduct_20261117';BUNDLE=TS/'data/bundle'
ARMS=('COSINE_1TO1','MASS_ACQUISITION','ASSOCIATION_CONTROL','PRIOR_MASS','FULL')
KEY=re.compile(r'[A-Z]{14}\Z');INDEX=re.compile(rb'(?:\{|,)"index":([0-9]+)(?:,|\})')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(65536),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def close(a,b):assert np.allclose(a,b,rtol=0,atol=3e-13),'Metric or aggregate disagreement'
def independent(products,truth):
    best={}
    for p in products:
        key=p['metric_key'];assert KEY.fullmatch(key)
        rank=tuple(p['ranking_tuple']);assert len(rank)==3 and np.isfinite(rank).all()
        order=rank+(p['presentation_hash'],)
        if key not in best or order<best[key]:best[key]=order
    ordered=sorted(best,key=best.get)
    if truth not in best:return np.zeros(3),len(best)
    rank=best[truth][:3];ahead=sum(best[k][:3]<rank for k in ordered);ties=sum(best[k][:3]==rank for k in ordered)
    possible=np.arange(ahead+1,ahead+ties+1,dtype=float)
    return np.array([1.,float(ahead==0)/ties,float(np.mean(1./possible))]),len(best)
def toys():
    def p(k,r,h):return {'metric_key':k*14,'ranking_tuple':r,'presentation_hash':h*64}
    a=p('A',(0,0,-1),'1');b=p('B',(0,0,-1),'2');c=p('C',(0,0,-2),'3')
    close(independent([a,b],'A'*14)[0],[1,.5,.75])
    close(independent([c,a,b],'A'*14)[0],[1,0,(.5+1/3)/2])
    assert not np.isclose((.5+1/3)/2,1/2.5)
    close(independent([a,dict(a,presentation_hash='4'*64),b],'A'*14)[0],[1,.5,.75])
    close(independent([],'A'*14)[0],[0,0,0])
    close(independent([a],'C'*14)[0],[0,0,0]);return 5
def intervals(values,components):
    groups=np.unique(components);rng=np.random.default_rng(20261117)
    sums=np.stack([values[components==g].sum(0) for g in groups]);counts=np.array([(components==g).sum() for g in groups])
    choices=rng.integers(len(groups),size=(1000,len(groups)))
    weights=np.stack([np.bincount(row,minlength=len(groups)) for row in choices])
    samples=((weights@sums.reshape(len(groups),-1))/(weights@counts)[:,None]).reshape((1000,)+values.shape[1:])
    return np.quantile(samples,[.025,.975],axis=0)
def main():
    assert not (HERE/'FREEZE.json').exists()
    sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
    limits.MEMORY_LIMIT=1024**3;controls=limits.resource_limits();done=threading.Event()
    def watcher():
        while not done.wait(.1):
            if time.process_time()-CPU0>=28:os._exit(124)
    threading.Thread(target=watcher,daemon=True).start();ntoys=toys()
    summary=read(EVAL/'SUMMARY.json');assert summary['status']=='COMPLETE' and summary['query_truth_opened']
    frozen=read(EVAL/'FREEZE.json');products_frozen=read(GEN/'PRODUCTS_FREEZE.json')
    assert sha(EVAL/'FREEZE.json')==summary['freeze_sha256'] and frozen['before_query_truth']
    assert sha(EVAL/'evaluate.py')==frozen['code_sha256'] and sha(EVAL/'PROTOCOL.txt')==frozen['protocol_sha256']
    assert sha(GEN/'PRODUCTS_FREEZE.json')==frozen['products_freeze_sha256']
    files={'evaluation_summary':EVAL/'SUMMARY.json','evaluation_freeze':EVAL/'FREEZE.json','products_freeze':GEN/'PRODUCTS_FREEZE.json',
           'identities':TS/'data/identities.jsonl','identity_metadata':BUNDLE/'identity_metadata.npz',
           'query_metrics':EVAL/'data/query_metrics.npz','bundle_manifest':BUNDLE/'bundle_manifest.json'}
    assert sha(files['identities'])==frozen['source_identity_bytes_sha256']==products_frozen['source_identities_sha256']
    assert sha(files['identity_metadata'])==frozen['identity_metadata_sha256']==products_frozen['identity_metadata_sha256']
    assert sha(files['bundle_manifest'])==products_frozen['bundle_manifest_sha256']=='29c8269685e7877077e4e8c5800a6256d2e0091ca5e97d24651fff28ad165cfd'
    assert sha(files['query_metrics'])==summary['private_metrics_sha256']
    assert set(products_frozen['arms'])==set(ARMS) and products_frozen['queries']==186
    for name,entry in products_frozen['files'].items():
        assert Path(name).name==name
        p=GEN/'data'/name;assert sha(p)==entry['sha256'] and p.stat().st_size==entry['bytes'];files[name]=p
    pins={k:sha(v) for k,v in files.items()}
    save(HERE/'FREEZE.json',{'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'input_hashes':pins,
        'producer_truth_already_opened':True,'before_auditor_private_values':True,'prior_cpu':summary['measured_phase_cpu_seconds'],
        'cpu_cap':30,'controls':controls,'synthetic_cases':ntoys})
    with np.load(files['identity_metadata'],allow_pickle=False) as z:queries=np.sort(z['evaluation_queries']);components=z['component'][queries]
    assert len(queries)==186 and np.array_equal(np.sort(np.load(files['query_indices.npy'],allow_pickle=False)),queries)
    allowed=set(map(int,queries));truth={}
    with files['identities'].open('rb') as f:
        for raw in f:
            indices=INDEX.findall(raw);assert len(indices)==1
            q=int(indices[0])
            if q not in allowed:continue
            item=json.loads(raw);assert item['index']==q and item['role']=='query' and item['split']=='heldout' and q not in truth
            truth[q]=item['key'];assert KEY.fullmatch(truth[q])
    assert set(truth)==allowed and len(set(truth.values()))==186
    records={};counts={arm:collections.Counter() for arm in ARMS}
    with files['products.jsonl'].open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line);pair=(row['arm'],row['query']);assert pair not in records and pair[0] in ARMS and pair[1] in allowed
            assert len(row['products'])<=25 and 0<=row['attempts']<=4096
            assert bool(row['products'])==(row.get('abstention') is None)
            records[pair]=row
    assert set(records)=={(a,q) for a in ARMS for q in allowed}
    values=np.zeros((186,5,3));lengths=np.zeros((186,5),int)
    for i,q in enumerate(queries):
        for j,arm in enumerate(ARMS):
            row=records[arm,int(q)];metric,n=independent(row['products'],truth[int(q)]);values[i,j]=metric;lengths[i,j]=n
            counts[arm].update(queries=1,products_emitted=len(row['products']),valid_unique_products=n,
                alias_duplicates=len(row['products'])-n,abstentions=int(n==0),truncated_queries=int(row['truncated']),attempts=row['attempts'])
    with np.load(files['query_metrics'],allow_pickle=False) as z:
        assert np.array_equal(z['query'],queries) and np.array_equal(z['component'],components)
        assert z['true_metric_key'].tolist()==[truth[int(q)] for q in queries] and z['arms'].tolist()==list(ARMS)
        assert np.array_equal(z['list_lengths'],lengths);close(z['metrics'],values)
    means=values.mean(0);hits=values[:,:,0].sum(0).astype(int);covered_components=len(np.unique(components[values[:,0,0]>0]))
    assert summary['cosine_covered_queries']==hits[0] and summary['cosine_covered_components']==covered_components
    gate=bool(hits[0]>=10 and covered_components>=4);assert gate==summary['cosine_absolute_gate_pass']
    close(intervals(values,components),summary['descriptive_component_bootstrap95'])
    comparisons={}
    for j,arm in enumerate(ARMS):
        e=summary['arms'][arm];close(means[j],e['means']);assert dict(counts[arm])==e['counts']
        assert int((lengths[:,j]==25).sum())==e['queries_with_25_products']
        if not j:continue
        delta=values[:,0]-values[:,j];resc=int(((values[:,0,0]==1)&(values[:,j,0]==0)).sum());loss=int(((values[:,0,0]==0)&(values[:,j,0]==1)).sum())
        net=int(hits[0]-hits[j]);c=summary['comparisons'][arm]
        assert (net,resc,loss)==(c['net_coverage_queries'],c['coverage_rescues'],c['coverage_losses'])
        close(delta.mean(0),c['mean_metric_differences']);close(intervals(delta,components),c['paired_component_bootstrap95'])
        required=j<4;assert c['required_control']==required
        if required:assert c['gate_pass']==(net>=5);gate=gate and net>=5
        comparisons[arm]={'net':net,'rescues':resc,'losses':loss,'required':required}
    assert bool(gate)==summary['generation_gate_pass']
    for name,p in files.items():assert sha(p)==pins[name]
    elapsed=time.process_time()-CPU0;total=summary['measured_phase_cpu_seconds']+elapsed+1
    assert elapsed<30 and total<1800
    result={'status':'PASS_INDEPENDENT_PRODUCT_METRIC_AUDIT','generation_gate_pass':bool(gate),'decision':summary['decision'],
        'queries':186,'components':len(np.unique(components)),'product_records':len(records),'covered_queries':dict(zip(ARMS,hits.tolist())),
        'means':dict(zip(ARMS,means.tolist())),'cosine_covered_components':covered_components,'comparisons':comparisons,
        'abstentions':{a:counts[a]['abstentions'] for a in ARMS},'truncated_queries':{a:counts[a]['truncated_queries'] for a in ARMS},
        'bootstrap_reproduced':True,'synthetic_cases':ntoys,'query_truth_records_decoded':len(truth),'other_identity_records_decoded':0,
        'cpu_seconds':elapsed,'prior_phase_cpu_seconds':summary['measured_phase_cpu_seconds'],'phase_cpu_with_one_second_reserve':total,
        'memory':limits.memory(),'freeze_sha256':sha(HERE/'FREEZE.json'),'chemistry_calls':0,'gpu_used':False,'cloud_usd':0}
    save(HERE/'VALIDATION.json',result);done.set();print(json.dumps(result),flush=True)
if __name__=='__main__':main()
