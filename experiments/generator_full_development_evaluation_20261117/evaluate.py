"""TG02 all301 evaluator. No query truth until three complete lists are checked."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import collections,ctypes,hashlib,importlib.util,json,math,re,sys,threading,traceback
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
GEN=ROOT/'experiments/transform_compositional_all301_20261117'
QUERY=ROOT/'experiments/generator_full_development_queries_20261117'
COS=ROOT/'experiments/generator_full_development_retrieval_20261117'
FS=ROOT/'experiments/fragment_subgraph_signal_20261117'
OLD=ROOT/'experiments/transform_compositional_evaluation_20261117'
HELPER_SHA='1e0382afba554c23d35771205ae1c35976617ceee32c9d2ab639e3013d883681'
TRUTH_SHA='8be9f8f77ea6cf3f4b7a133ccfc69c72195a3e12567ee9c58625b6577f00f15e'
GROUP_SHA='997367003294474936eb8a480d34e7e98e041b931de6cf2ef0b31514e6fbe1c0'
BASELINE_SHA='695c19a89a119f3e33a10b8d0dedd88bf13ad846d7fe21ca3e5d8ddc27c92f1c'
HIST_ROWS_SHA='c526cb01781a086d1b55550acb957d57af8b608c76467277b7864b8d2693d685'
HIST_FREEZE_SHA='393eaded697d1392071c0e086f57345640cf81b9231c6dca5202e3c8e9bbd0c5'
ARMS=('COSINE_1TO1','PRIOR_MASS','GRAPH_ASSOC_CONTROL');SEED=20261117;CPU_CAP=120.
KEY=re.compile(r'[A-Z]{14}\Z')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(65536),b''):h.update(b)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)
def guard():
    if time.process_time()-CPU0>=CPU_CAP-2:raise TimeoutError('TG02 evaluation CPU allocation')
def controls():
    sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert k.SetProcessAffinityMask(k.GetCurrentProcess(),2);limits.MEMORY_LIMIT=2*1024**3
    return limits,limits.resource_limits()
def pure_metrics():
    frozen=read(OLD/'FREEZE.json');assert sha(OLD/'evaluate.py')==frozen['code_sha256']
    spec=importlib.util.spec_from_file_location('audited_tg01_metrics',OLD/'evaluate.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.tests();return module
def bootstrap(values,groups):
    unique=np.unique(groups);counts=np.asarray([np.sum(groups==g) for g in unique]);sums=np.stack([values[groups==g].sum(0) for g in unique]);rng=np.random.default_rng(SEED)
    samples=np.empty((1000,)+values.shape[1:])
    for i in range(1000):
        if i%100==0:guard()
        idx=rng.integers(len(unique),size=len(unique));samples[i]=sums[idx].sum(0)/counts[idx].sum()
    return np.quantile(samples,[.025,.975],axis=0).tolist()
def truth_keys_only(ids):
    """Pinned flat301 cache: decode key scalars, never scaffold/family strings."""
    path=FS/'data/dev_truth.json';assert sha(path)==TRUTH_SHA;raw=path.read_bytes();out=[]
    assert len(re.findall(rb'"key"\s*:\s*"[A-Z]{14}"',raw))==301
    for q in ids:
        guard();tag=re.escape(json.dumps(q).encode('utf-8'))
        matches=re.findall(rb'(?:\{|,)\s*'+tag+rb'\s*:\s*\{([^{}]*)\}',raw);assert len(matches)==1
        keys=re.findall(rb'"key"\s*:\s*"([A-Z]{14})"',matches[0]);assert len(keys)==1
        out.append(keys[0].decode('ascii'))
    assert len(out)==len(set(out))==301;return np.asarray(out)
def historical_v589(ids,cos_hit):
    """Previously audited301 cached outcomes only; no500-row CSV decoding."""
    path=FS/'data/evaluation/per_identity.jsonl';freeze_path=FS/'data/evaluation/FREEZE.json'
    assert sha(path)==HIST_ROWS_SHA and sha(freeze_path)==HIST_FREEZE_SHA
    frozen=read(freeze_path);assert frozen['inputs']['baseline']==BASELINE_SHA and frozen['inputs']['dev_truth']==TRUTH_SHA and frozen['metric_helper_sha256']==HELPER_SHA
    public=read(FS/'EVALUATION_SUMMARY.json');assert public['private_rows_sha256']==HIST_ROWS_SHA
    # Only query IDs and the V589 numeric block are decoded from this301-only cache.
    found={}
    with path.open('rb') as f:
        for line in f:
            guard();qparts=re.findall(rb'"query"\s*:\s*("(?:[^"\\]|\\.)*")',line);vparts=re.findall(rb'"V589"\s*:\s*(\{[^{}]*\})',line)
            assert len(qparts)==len(vparts)==1;q=json.loads(qparts[0]);assert q in ids and q not in found
            v=json.loads(vparts[0]);rank=int(v['rank_min']);assert rank==v['rank_max'] and 0<=rank<=25
            assert abs(v['mrr25']-(1/rank if rank else 0))<1e-12 and v['top1']==float(rank==1)
            found[q]=rank>0
    assert set(found)==set(ids);hits=np.asarray([found[q] for q in ids],bool)
    np.save(DATA/'V589_historical_hits.npy',hits,allow_pickle=False)
    return {'status':'VALIDATED_HISTORICAL301_CACHE','historical_covered_queries':int(hits.sum()),'historical_coverage25':float(hits.mean()),
      'COS_covered_historically_missing':int(np.sum(cos_hit&~hits)),'historical_only_covered':int(np.sum(hits&~cos_hit)),
      'oracle_union_covered_queries':int(np.sum(hits|cos_hit)),'oracle_union_coverage25':float(np.mean(hits|cos_hit)),
      'executable_merged_ranking_tested':False,'B_star_comparison':False,'baseline500_rows_decoded':0,'baseline_chemistry_recomputed':0,
      'cached_rows_sha256':HIST_ROWS_SHA,'cached_freeze_sha256':HIST_FREEZE_SHA,'original_baseline_sha256':BASELINE_SHA}
def main():
    DATA.mkdir(exist_ok=True);assert not (HERE/'FREEZE.json').exists();limits,control=controls();metrics=pure_metrics()
    seal=read(GEN/'PRODUCTS_FREEZE.json');assert set(seal['arms'])==set(ARMS) and seal['queries']==301 and seal['records']==903
    assert seal['status'].startswith('COMPLETE') and seal['helper_sha256']==HELPER_SHA==sha(ROOT/'tools/metric_key.py')
    assert seal['query_structures_or_truth_read'] is False and seal['phase2_freeze_sha256']==sha(GEN/'GENERATION_FREEZE.json')
    assert {'products.jsonl','query_indices.npy','metric_cache.jsonl','ranked_anchors.jsonl'}<=set(seal['files'])
    for name,entry in seal['files'].items():
        assert Path(name).name==name;assert (GEN/'data'/name).stat().st_size==entry['bytes'] and sha(GEN/'data'/name)==entry['sha256']
    assert seal['query_export_summary_sha256']==sha(QUERY/'SUMMARY.json') and seal['query_ids_sha256']==sha(QUERY/'data/query_ids.json')
    assert seal['query_metadata_sha256']==sha(QUERY/'data/query_metadata.npz') and seal['reference_manifest_sha256']==sha(GEN/'data/reference_manifest.json')
    assert seal['cos_scores_freeze_sha256']==sha(COS/'SCORES_FREEZE.json')
    assert seal['cos_summary_sha256']==sha(COS/'SUMMARY.json')
    scripts=[p for p in GEN.glob('*.py') if sha(p)==seal['code_sha256']];assert len(scripts)==1
    assert sha(GEN/'GENERATION_PROTOCOL.txt')==seal['protocol_sha256']
    query_receipt=read(QUERY/'SUMMARY.json');cos_receipt=read(COS/'SUMMARY.json');ref_receipt=read(GEN/'REFERENCE_SUMMARY.json');gen_receipt=read(GEN/'GENERATION_SUMMARY.json')
    assert query_receipt['all301_included'] and cos_receipt['status']=='COMPLETE_ALL301_COMPATIBLE_BANK_COSINE'
    assert query_receipt['cpu_total_with_schema_allowance']==1.921875 and cos_receipt['cpu_seconds_this_worker']<=1800
    # Field names for generation CPU are emitted by the generator, not inferred from wall time.
    gen_cpu=float(gen_receipt['cpu_seconds_this_worker']);assert gen_cpu==float(gen_receipt['cpu_seconds']);ref_cpu=float(ref_receipt['cpu_seconds'])
    assert gen_receipt['status']==seal['status'] and gen_receipt['products_freeze_sha256']==sha(GEN/'PRODUCTS_FREEZE.json')
    assert ref_cpu+gen_cpu<=1500
    prior=query_receipt['cpu_total_with_schema_allowance']+cos_receipt['cpu_seconds_this_worker']+ref_cpu+gen_cpu
    assert abs(prior-seal['measured_phase_cpu_seconds'])<1e-9 and abs(prior-gen_receipt['measured_phase_cpu_seconds'])<1e-9
    assert prior+150<=3600
    ids=read(QUERY/'data/query_ids.json');assert isinstance(ids,list) and len(ids)==len(set(ids))==301 and ids==sorted(ids)
    emitted=np.load(GEN/'data/query_indices.npy',allow_pickle=False);assert np.array_equal(emitted,np.arange(301))
    with np.load(QUERY/'data/query_metadata.npz',allow_pickle=False) as z:groups=z['group'];domain=z['domain_ok']
    reference=read(GEN/'data/reference_manifest.json');rp=GEN/'data/reference_metadata.npz';assert sha(rp)==reference['files']['reference_metadata.npz']['sha256']
    with np.load(rp,allow_pickle=False) as z:perm=z['structure_permutation'];ref_group=z['group_id']
    assert np.array_equal(np.sort(perm),np.arange(52189)) and np.array_equal(ref_group,ref_group[perm])
    perm_path=GEN/'data/structure_permutation.npy'
    assert sha(perm_path)==seal['files']['structure_permutation.npy']['sha256'] and np.array_equal(np.load(perm_path,allow_pickle=False),perm)
    assert hashlib.sha256(perm.astype('<i4').tobytes()).hexdigest()==seal['structure_permutation_sha256']
    save(HERE/'FREEZE.json',{'before_query_truth_and_historical_outcomes':True,'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),
      'products_freeze_sha256':sha(GEN/'PRODUCTS_FREEZE.json'),'pure_metrics_source_sha256':sha(OLD/'evaluate.py'),'truth_cache_sha256_expected':TRUTH_SHA,
      'groups_cache_sha256_expected':GROUP_SHA,'historical_rows_sha256_expected':HIST_ROWS_SHA,'prior_current_phase_cpu_seconds':prior,
      'cpu_cap_evaluator':CPU_CAP,'audit_reserved':30,'phase_cap':3600,'controls':control,'pid':os.getpid()})
    done=threading.Event()
    def watchdog():
        while not done.wait(.1):
            if time.process_time()-CPU0>=CPU_CAP:
                save(HERE/'WATCHDOG.json',{'status':'INCOMPLETE','cpu_seconds':time.process_time()-CPU0,'prior_current_phase_cpu_seconds':prior});os._exit(124)
    threading.Thread(target=watchdog,daemon=True).start();state={'status':'INCOMPLETE','query_truth_opened':False}
    try:
        ranked={};effective=0;all_changed=0
        with (GEN/'data/ranked_anchors.jsonl').open(encoding='utf-8') as f:
            for line in f:
                guard();r=json.loads(line);q=int(r['query']);assert q in range(301) and q not in ranked
                a=np.asarray(r['cos_ids'],np.int32);mapped=np.asarray(r['mapped_ids'],np.int32);p=np.asarray(r['prior_ids'],np.int32)
                assert len(a)==len(mapped)<=25 and len(p)<=25 and len(set(map(int,a)))==len(a) and len(set(map(int,p)))==len(p)
                assert ((a>=0)&(a<52189)).all() and ((p>=0)&(p<52189)).all() and np.array_equal(perm[a],mapped)
                changed=int(np.sum(a!=mapped));assert changed==r['changed_count'];effective+=len(a)==25 and changed>=13;all_changed+=changed;ranked[q]=r
        assert set(ranked)==set(range(301));control_pass=effective>=50
        assert seal['graph_effectiveness']['queries_with_at_least13_changed_of25']==effective and seal['graph_effectiveness']['gate_pass']==control_pass
        records={};normalized={};texts=set();counts={arm:collections.Counter() for arm in ARMS}
        with (GEN/'data/products.jsonl').open(encoding='utf-8') as f:
            for line in f:
                guard();r=json.loads(line);arm=r['arm'];q=int(r['query']);assert arm in ARMS and q in range(301) and (arm,q) not in records
                assert 0<=r['attempts']<=4096 and isinstance(r['truncated'],bool)
                candidates,duplicates=metrics.normalize(r['products']);assert bool(candidates)==(r.get('abstention') is None)
                for p in r['products']:assert isinstance(p.get('smiles'),str) and p['smiles'];texts.add(p['smiles'])
                records[arm,q]=r;normalized[arm,q]=candidates;counts[arm].update(queries=1,products_emitted=len(r['products']),unique_products=len(candidates),alias_duplicates=duplicates,
                    abstentions=int(not candidates),truncated_queries=int(r['truncated']),attempts=r['attempts'])
        assert set(records)=={(arm,q) for arm in ARMS for q in range(301)}
        changed_product_sets=sum({key for key,_ in normalized[ARMS[0],q]}!={key for key,_ in normalized[ARMS[2],q]} for q in range(301))
        assert changed_product_sets==gen_receipt['queries_with_changed_product_set']
        cache={};cache_rows=0
        with (GEN/'data/metric_cache.jsonl').open(encoding='utf-8') as f:
            for line in f:
                guard();r=json.loads(line);cache_rows+=1
                if r['smiles'] not in texts:continue
                key=r['metric_key'];assert isinstance(key,str) and KEY.fullmatch(key)
                if r['smiles'] in cache:assert cache[r['smiles']]==key
                cache[r['smiles']]=key
        assert set(cache)==texts
        for r in records.values():
            for p in r['products']:assert cache[p['smiles']]==p['metric_key']
        # Every list/cache/assignment is complete. Ineffective GRAPH permits only descriptive results.
        state['query_truth_opened']=True;truth=truth_keys_only(ids)
        assert sha(FS/'data/dev_groups.json')==GROUP_SHA;original_groups=read(FS/'data/dev_groups.json')
        assert set(original_groups)==set(ids) and np.array_equal(groups,np.asarray([original_groups[q] for q in ids]))
        values=np.asarray([[metrics.metrics(normalized[arm,q],truth[q]) for arm in ARMS] for q in range(301)])
        lengths=np.asarray([[len(normalized[arm,q]) for arm in ARMS] for q in range(301)])
        np.savez(DATA/'query_metrics.npz',query_index=np.arange(301),query_id=np.asarray(ids),group=groups,true_metric_key=truth,metrics=values,list_lengths=lengths,arms=np.asarray(ARMS))
        hit=values[:,0,0].astype(bool);covered_groups=len(np.unique(groups[hit]));absolute=int(hit.sum())>=10 and covered_groups>=4
        comparisons={};numeric_gate=absolute
        for j,arm in enumerate(ARMS[1:],start=1):
            delta=values[:,0]-values[:,j];rescues=(values[:,0,0]==1)&(values[:,j,0]==0);losses=(values[:,0,0]==0)&(values[:,j,0]==1)
            c={'net_coverage_queries':int(delta[:,0].sum()),'coverage_rescues':int(rescues.sum()),'coverage_losses':int(losses.sum()),
               'mean_metric_differences':delta.mean(0).tolist(),'paired_group_bootstrap95':bootstrap(delta,groups)}
            c['numeric_gate_pass']=c['net_coverage_queries']>=5 and c['mean_metric_differences'][2]>=.01;numeric_gate=numeric_gate and c['numeric_gate_pass'];comparisons[arm]=c
        overall=bool(numeric_gate and control_pass)
        state.update(status='COMPLETE',decision='CONTROL_INSUFFICIENT' if not control_pass else ('PASS_ALL301_DEVELOPMENT_GATE' if overall else 'NO_PASS'),generation_gate_pass=overall,
            numerical_outcome_gate_pass=bool(numeric_gate),graph_effectiveness_gate_pass=bool(control_pass),graph_effective_queries=effective,graph_changed_anchor_assignments=all_changed,
            graph_queries_with_changed_product_set=changed_product_sets,
            queries=301,groups=len(np.unique(groups)),cosine_covered_queries=int(hit.sum()),cosine_covered_groups=covered_groups,cosine_absolute_gate_pass=bool(absolute),
            metric_order=['coverage25','top1','mrr25'],arms={a:{'means':values[:,j].mean(0).tolist(),'counts':dict(counts[a])} for j,a in enumerate(ARMS)},
            comparisons=comparisons,descriptive_group_bootstrap95=bootstrap(values,groups),bootstrap_replicates=1000,bootstrap_seed=SEED,
            product_cache_audit={'cache_rows_scanned':cache_rows,'emitted_unique_exact_smiles':len(texts),'matched_entries':len(cache),'mismatches':0,'chemistry_recomputed':0},
            query_domain_valid=int(domain.sum()),all301_in_denominator=True,oracle_editable_anchor_filter=False,query_key_scalars_decoded=301,protected199_values_decoded=0,
            query_full_smiles_or_scaffold_decoded=False,query_truth_outside_reference_by_prior_exclusion=True,external_catalogue_novelty_audited=False,
            scope='Historical301 development, not newly blind confirmation or a reproduced B* run',private_metrics_sha256=sha(DATA/'query_metrics.npz'))
        try:state['historical_V589']=historical_v589(ids,hit)
        except Exception as exc:state['historical_V589']={'status':'UNAVAILABLE_CHAIN_NOT_VALIDATED','error_type':type(exc).__name__,'primary_result_unchanged':True}
    except BaseException as exc:state['error_type']=type(exc).__name__;state['error_frames']=[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(exc.__traceback__)]
    finally:
        state.update(cpu_seconds=time.process_time()-CPU0,measured_current_phase_cpu_seconds=prior+time.process_time()-CPU0,historical_bridge_cpu_seconds_separate=5.375,
                     memory=limits.memory(),wall_seconds=time.monotonic()-WALL0,freeze_sha256=sha(HERE/'FREEZE.json'),gpu_used=False,new_downloads=0)
        save(HERE/'SUMMARY.json',state);done.set();print(state.get('decision',state['status']))
if __name__=='__main__':main()
