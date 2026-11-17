"""TG01 sealed-product evaluator. No generation, fitting or chemical recalculation."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import collections,ctypes,hashlib,json,math,re,sys,threading
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
GEN=ROOT/'experiments/transform_compositional_generator_20261117'
TS=ROOT/'experiments/structural_transform_multiadduct_20261117';BUNDLE=TS/'data/bundle'
MODEL=ROOT/'experiments/structural_transform_model_20261117'
HELPER_SHA='1e0382afba554c23d35771205ae1c35976617ceee32c9d2ab639e3013d883681'
BUNDLE_SHA='29c8269685e7877077e4e8c5800a6256d2e0091ca5e97d24651fff28ad165cfd'
ARMS=('COSINE_1TO1','MASS_ACQUISITION','ASSOCIATION_CONTROL','PRIOR_MASS','FULL')
CONTROLS=ARMS[1:4];KEY=re.compile(r'[A-Z]{14}\Z');INDEX=re.compile(rb'(?:\{|,)"index":([0-9]+)(?:,|\})')
SEED=20261117;ALLOWANCE=0.;PRIOR=0.
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(65536),b''):h.update(b)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)
def guard():
    if time.process_time()-CPU0>=ALLOWANCE-2:raise TimeoutError('TG01 evaluation cumulative CPU allowance')
def memory_controls():
    sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert k.SetProcessAffinityMask(k.GetCurrentProcess(),2);limits.MEMORY_LIMIT=2*1024**3
    return limits,limits.resource_limits()
def normalize(products):
    assert isinstance(products,list) and len(products)<=25
    best={};duplicates=0
    for p in products:
        key=p.get('metric_key');assert isinstance(key,str) and KEY.fullmatch(key),'Invalid product metric key'
        priority=p['ranking_tuple'];assert len(priority)==3 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in priority)
        assert priority[0]>=0 and 0<=priority[1]<=1.000000000001 and priority[2]<=-1
        rank=p['anchor_rank'];assert isinstance(rank,int) and 0<=rank<25
        digest=p['presentation_hash'];assert isinstance(digest,str) and re.fullmatch(r'[a-f0-9]{64}',digest)
        order=tuple(float(v) for v in priority)+(digest,)
        if key in best:duplicates+=1
        if key not in best or order<best[key][0]:best[key]=(order,tuple(float(v) for v in priority))
    ordered=sorted(best,key=lambda k:best[k][0])
    return [(key,best[key][1]) for key in ordered],duplicates
def metrics(candidates,truth):
    assert isinstance(truth,str) and KEY.fullmatch(truth)
    assert len(candidates)<=25 and len({r[0] for r in candidates})==len(candidates)
    for key,priority in candidates:
        if key!=truth:continue
        ranks=[j+1 for j,(_,p) in enumerate(candidates) if p==priority]
        return np.asarray([1.,1./len(ranks) if min(ranks)==1 else 0.,sum(1./r for r in ranks)/len(ranks)])
    return np.zeros(3)
def tests():
    a='A'*14;b='B'*14;c='C'*14
    assert np.allclose(metrics([(a,(0.,0.,-1.)),(b,(0.,0.,-1.))],a),[1.,.5,.75])
    assert np.allclose(metrics([(c,(0.,0.,-1.)),(a,(1.,0.,-1.)),(b,(1.,0.,-1.))],a),[1.,0.,(1/2+1/3)/2])
    assert np.array_equal(metrics([],a),np.zeros(3))
    def product(key,priority,digest):return {'metric_key':key,'ranking_tuple':priority,'anchor_rank':0,'presentation_hash':digest*64}
    dedup,n=normalize([product(a,[1.,0.,-1.],'a'),product(b,[0.,0.,-1.],'b'),product(a,[0.,0.,-1.],'c')])
    assert n==1 and len(dedup)==2 and np.allclose(metrics(dedup,a),[1.,.5,.75])
    try:metrics([],None)
    except AssertionError:pass
    else:raise AssertionError('None must not become a truth')
    return True
def bootstrap(values,components):
    unique=np.unique(components);counts=np.asarray([np.sum(components==c) for c in unique]);sums=np.stack([values[components==c].sum(0) for c in unique]);rng=np.random.default_rng(SEED)
    rows=np.empty((1000,)+values.shape[1:])
    for i in range(1000):
        if i%100==0:guard()
        choose=rng.integers(len(unique),size=len(unique));rows[i]=sums[choose].sum(0)/counts[choose].sum()
    return np.quantile(rows,[.025,.975],axis=0).tolist()
def extract_truth(queries):
    allowed=set(map(int,queries));truth={};scanned=0;decoded=0
    with (TS/'data/identities.jsonl').open('rb') as f:
        for line in f:
            guard();matches=INDEX.findall(line);assert len(matches)==1
            index=int(matches[0]);scanned+=1
            if index not in allowed:continue
            row=json.loads(line);decoded+=1
            assert row['index']==index and row['role']=='query' and row['split']=='heldout'
            key=row['key'];assert isinstance(key,str) and KEY.fullmatch(key) and index not in truth
            truth[index]=key
    assert set(truth)==allowed and len(set(truth.values()))==len(queries)==186 and decoded==186
    return truth,{'opaque_lines_scanned':scanned,'query_truth_records_decoded':decoded,'other_identity_records_decoded':0,'chemistry_recomputed':0}
def main():
    global ALLOWANCE,PRIOR
    tests();DATA.mkdir(exist_ok=True);assert not (HERE/'FREEZE.json').exists()
    limits,control=memory_controls();sealed=read(GEN/'PRODUCTS_FREEZE.json')
    assert sealed['status']=='COMPLETE_PRODUCTS_NO_QUERY_TRUTH' and sealed['records']==930 and sealed['query_structures_or_truth_read'] is False
    assert sealed['code_sha256']==sha(GEN/'generate_heldout.py') and sealed['protocol_sha256']==sha(GEN/'PHASE2_PROTOCOL.txt')
    assert sealed['phase2_freeze_sha256']==sha(GEN/'PHASE2_FREEZE.json')
    assert set(sealed['arms'])==set(ARMS) and sealed['queries']==186 and sealed['helper_sha256']==HELPER_SHA==sha(ROOT/'tools/metric_key.py')
    assert {'products.jsonl','query_indices.npy','metric_cache.jsonl'}<=set(sealed['files'])
    for name,entry in sealed['files'].items():
        assert Path(name).name==name;assert (GEN/'data'/name).stat().st_size==entry['bytes'] and sha(GEN/'data'/name)==entry['sha256']
    PRIOR=float(sealed['measured_phase_cpu_seconds']);ALLOWANCE=min(120.,1800.-PRIOR-30.);assert ALLOWANCE>=10
    ts_summary=read(TS/'SUMMARY.json');ts_freeze=read(TS/'FREEZE.json');manifest=read(BUNDLE/'bundle_manifest.json')
    assert sealed['bundle_manifest_sha256']==BUNDLE_SHA==sha(BUNDLE/'bundle_manifest.json')
    assert sealed['source_identities_sha256']==ts_summary['outputs']['identities.jsonl']
    assert sealed['identity_metadata_sha256']==manifest['files']['identity_metadata.npz']['sha256']
    assert ts_summary['status']=='COMPLETE_GATE_PASS' and ts_freeze['metric_helper_sha256']==HELPER_SHA
    assert sha(TS/'FREEZE.json')==ts_summary['freeze_sha256'] and sha(TS/'data/identities.jsonl')==ts_summary['outputs']['identities.jsonl']
    assert sha(BUNDLE/'identity_metadata.npz')==manifest['files']['identity_metadata.npz']['sha256']
    with np.load(BUNDLE/'identity_metadata.npz',allow_pickle=False) as z:queries=np.sort(z['evaluation_queries']);components=z['component'][queries];split=z['split'];role=z['role']
    emitted=np.load(GEN/'data/query_indices.npy',allow_pickle=False);assert np.array_equal(np.sort(emitted),queries) and len(queries)==186 and len(set(map(int,queries)))==186
    assert (split[queries]==1).all() and (role[queries]==2).all()
    save(HERE/'FREEZE.json',{'before_query_truth':True,'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'products_freeze_sha256':sha(GEN/'PRODUCTS_FREEZE.json'),
         'source_identity_bytes_sha256':sha(TS/'data/identities.jsonl'),'identity_metadata_sha256':sha(BUNDLE/'identity_metadata.npz'),'helper_sha256':HELPER_SHA,
         'prior_phase_cpu_seconds':PRIOR,'evaluation_cpu_cap_seconds':ALLOWANCE,'phase_cap_seconds':1800,'independent_audit_reserved_seconds':30,'controls':control,'pid':os.getpid()})
    done=threading.Event()
    def watchdog():
        while not done.wait(.1):
            if time.process_time()-CPU0>=ALLOWANCE:
                save(HERE/'WATCHDOG.json',{'status':'INCOMPLETE','cpu_seconds':time.process_time()-CPU0,'prior_phase_cpu_seconds':PRIOR});os._exit(124)
    threading.Thread(target=watchdog,daemon=True).start();state={'status':'INCOMPLETE','query_truth_opened':False}
    try:
        records={};normalized={};counts={arm:collections.Counter() for arm in ARMS};allowed=set(map(int,queries));needed_texts=set()
        with (GEN/'data/products.jsonl').open(encoding='utf-8') as f:
            for line in f:
                guard();r=json.loads(line);arm=r['arm'];q=int(r['query']);assert arm in ARMS and q in allowed and (arm,q) not in records
                assert isinstance(r['attempts'],int) and 0<=r['attempts']<=4096 and isinstance(r['truncated'],bool)
                candidates,duplicates=normalize(r['products']);assert bool(candidates)==(r.get('abstention') is None)
                for p in r['products']:
                    assert isinstance(p.get('smiles'),str) and p['smiles'];needed_texts.add(p['smiles'])
                records[arm,q]=r;normalized[arm,q]=candidates;counts[arm].update(queries=1,products_emitted=len(r['products']),valid_unique_products=len(candidates),alias_duplicates=duplicates,
                    abstentions=int(not candidates),truncated_queries=int(r['truncated']),attempts=r['attempts'])
        assert set(records)=={(arm,int(q)) for arm in ARMS for q in queries}
        matched_cache={};cache_rows=0
        with (GEN/'data/metric_cache.jsonl').open(encoding='utf-8') as f:
            for line in f:
                guard();cached=json.loads(line);cache_rows+=1;text=cached['smiles']
                if text not in needed_texts:continue
                key=cached['metric_key'];assert isinstance(key,str) and KEY.fullmatch(key)
                if text in matched_cache:assert matched_cache[text]==key
                matched_cache[text]=key
        assert set(matched_cache)==needed_texts
        for r in records.values():
            for p in r['products']:assert matched_cache[p['smiles']]==p['metric_key']
        state['product_cache_audit']={'cache_rows_scanned':cache_rows,'emitted_unique_exact_smiles':len(needed_texts),'matched_exact_cache_entries':len(matched_cache),'mismatches':0,'chemistry_recomputed':0}
        # All five complete lists have now been checked. Only here may truth enter.
        state['query_truth_opened']=True;truth,truth_audit=extract_truth(queries)
        keys=np.asarray([truth[int(q)] for q in queries]);save(DATA/'truth_access.json',truth_audit)
        values=np.asarray([[metrics(normalized[arm,int(q)],truth[int(q)]) for arm in ARMS] for q in queries])
        lengths=np.asarray([[len(normalized[arm,int(q)]) for arm in ARMS] for q in queries])
        np.savez(DATA/'query_metrics.npz',query=queries,component=components,true_metric_key=keys,metrics=values,list_lengths=lengths,arms=np.asarray(ARMS))
        means=values.mean(0);cos_hits=values[:,0,0].astype(bool);cos_components=len(np.unique(components[cos_hits]));coverage_gate=int(cos_hits.sum())>=10 and cos_components>=4
        comparisons={};gate=coverage_gate
        for arm in ARMS[1:]:
            j=ARMS.index(arm);delta=values[:,0]-values[:,j];rescues=(values[:,0,0]==1)&(values[:,j,0]==0);losses=(values[:,0,0]==0)&(values[:,j,0]==1)
            item={'net_coverage_queries':int(delta[:,0].sum()),'coverage_rescues':int(rescues.sum()),'coverage_losses':int(losses.sum()),
                  'mean_metric_differences':delta.mean(0).tolist(),'paired_component_bootstrap95':bootstrap(delta,components),'required_control':arm in CONTROLS}
            if arm in CONTROLS:item['gate_pass']=item['net_coverage_queries']>=5;gate=gate and item['gate_pass']
            comparisons[arm]=item
        state.update(status='COMPLETE',decision='PASS_COMPOSITIONAL_DEVELOPMENT_GATE' if gate else 'NO_PASS',generation_gate_pass=bool(gate),
          query_count=186,components=len(np.unique(components)),eligible_queries=186,total_heldout_queries=5031,metric_order=['coverage_at25','top1','mrr_at25'],
          arms={arm:{'means':means[j].tolist(),'counts':dict(counts[arm]),'queries_with_25_products':int(np.sum(lengths[:,j]==25))} for j,arm in enumerate(ARMS)},
          cosine_covered_queries=int(cos_hits.sum()),cosine_covered_components=cos_components,cosine_absolute_gate_pass=bool(coverage_gate),comparisons=comparisons,
          descriptive_component_bootstrap95=bootstrap(values,components),bootstrap_replicates=1000,bootstrap_seed=SEED,bootstrap_intervals_descriptive=True,
          neutral_ties_within_emitted_lists=True,capped_out_products_included=False,query_truth_access=truth_audit,product_chemistry_recomputed=0,
          scope='Same public-development186 after TS03; conditional generation, not independent CASMI/B* or natural novelty proof',
          query_truth_outside_fit_and_anchor_bank_by_closed_TS03_partition=True,all_generated_products_novel=None,external_catalogue_membership_audited=False,
          private_metrics_sha256=sha(DATA/'query_metrics.npz'))
    except BaseException as exc:
        import traceback
        state['error_type']=type(exc).__name__;state['error_frames']=[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(exc.__traceback__)]
    finally:
        state.update(cpu_seconds=time.process_time()-CPU0,measured_phase_cpu_seconds=PRIOR+time.process_time()-CPU0,wall_seconds=time.monotonic()-WALL0,
                     memory=limits.memory(),freeze_sha256=sha(HERE/'FREEZE.json'),gpu_used=False,new_downloads=0)
        save(HERE/'SUMMARY.json',state);done.set();print(state.get('decision',state['status']))
if __name__=='__main__':main()
