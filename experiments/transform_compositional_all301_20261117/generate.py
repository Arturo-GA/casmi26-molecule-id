"""TG02 all301 three-arm composition; query identities remain opaque until evaluation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import collections,ctypes,hashlib,importlib.util,json,math,sys
from pathlib import Path
import numpy as np
from rdkit import rdBase
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
TG=ROOT/'experiments/transform_compositional_generator_20261117'
QUERY=ROOT/'experiments/generator_full_development_queries_20261117'
COS=ROOT/'experiments/generator_full_development_retrieval_20261117'
TS3=ROOT/'experiments/structural_transform_multiadduct_20261117'
sys.path.insert(0,str(TG));import generator as gen
spec=importlib.util.spec_from_file_location('tg02_inventory',TG/'generate_heldout.py');inv=importlib.util.module_from_spec(spec);spec.loader.exec_module(inv)
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
ARMS=('COSINE_1TO1','PRIOR_MASS','GRAPH_ASSOC_CONTROL')
REF_CPU=51.6875;STATE={'stage':'initializing','records':0,'queries_completed':0}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)

def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():yield json.loads(line)

def guard():
    if REF_CPU+time.process_time()-CPU0+10>=1500:raise TimeoutError('TG02 references+generation1500CPU cap')

def rank_top25(refs,values,hashes):
    order=np.argsort(-np.asarray(values),kind='stable');ranked=[];start=0;priority=0
    while start<len(order) and len(ranked)<25:
        end=start+1;first=float(values[order[start]])
        while end<len(order):
            value=float(values[order[end]])
            if math.isfinite(first)!=math.isfinite(value) or (math.isfinite(first) and abs(first-value)>1e-7):break
            end+=1
        group=sorted((int(refs[j]) for j in order[start:end]),key=lambda i:hashes[i])
        ranked.extend((i,priority) for i in group[:25-len(ranked)]);priority+=1;start=end
    return ranked

def main():
    global REF_CPU
    assert rdBase.rdkitVersion=='2026.03.3';controls=limits.resource_limits()
    if controls['original_mask']&4:
        k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p
        k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        assert k.SetProcessAffinityMask(k.GetCurrentProcess(),4);controls['logical_cpu']=2
    assert not (HERE/'GENERATION_FREEZE.json').exists(),'Preserve attempt and cumulative CPU'
    rr=read(HERE/'REFERENCE_SUMMARY.json');rm=read(DATA/'reference_manifest.json');rf=read(HERE/'REFERENCE_FREEZE.json')
    assert rr['status']=='READY_REFERENCE_CONTROL_NO_QUERY_VALUES' and sha(DATA/'reference_manifest.json')==rr['manifest_sha256']
    assert sha(HERE/'REFERENCE_FREEZE.json')==rr['reference_freeze_sha256'];REF_CPU=rr['cpu_seconds']
    for name,e in rm['files'].items():assert sha(DATA/name)==e['sha256']
    qr=read(QUERY/'SUMMARY.json');assert qr['status']=='COMPLETE_ALL301_QUERY_VIEWS_NO_TRUTH' and qr['queries']==301
    assert sha(QUERY/'FREEZE.json')==qr['freeze_sha256']
    sf=read(COS/'SCORES_FREEZE.json');cs=read(COS/'SUMMARY.json')
    assert sf['status']==cs['status']=='COMPLETE_ALL301_COMPATIBLE_BANK_COSINE'
    # The scorer supplies own CPU independently of the root query-export accounting.
    cosine_cpu=float(cs['cpu_seconds_this_worker']);assert 0<=float(sf['cpu_seconds_this_worker'])<=cosine_cpu<=1800
    vs=read(TG/'SUMMARY.json');vf=read(TG/'FREEZE.json');tf=read(TG/'PHASE2_FREEZE.json')
    assert sha(TG/'generator.py')==vf['generator_sha256'] and sha(TG/'generate_heldout.py')==tf['code_sha256']
    assert sha(ROOT/'tools/metric_key.py')==vf['metric_helper_sha256']
    assert read(TG/'DELTA_CHECK.json')['train_certificates_validated']==4756
    sources={'reference_manifest':DATA/'reference_manifest.json','reference_metadata':DATA/'reference_metadata.npz',
             'reference_groups':DATA/'reference_groups.jsonl','parents':TS3/'data/parents.jsonl',
             'query_export_summary':QUERY/'SUMMARY.json','query_ids':QUERY/'data/query_ids.json',
             'query_metadata':QUERY/'data/query_metadata.npz','query_spectra':QUERY/'data/query_spectra.npz',
             'cos_scores_freeze':COS/'SCORES_FREEZE.json','cos_summary':COS/'SUMMARY.json','bank_q':COS/'data/bank_q.npy','bank_r':COS/'data/bank_r.npy',
             'cos_scores':COS/'data/COSINE_1TO1_scores.npy','rules':TG/'data/rules.json','delta_check':TG/'DELTA_CHECK.json'}
    assert sha(sources['parents'])==rm['source_parents_sha256']
    for name in ('query_ids','query_metadata','query_spectra'):
        assert sha(sources[name])==qr['files'][sources[name].name]['sha256']
    for name in ('bank_q','bank_r','cos_scores'):
        entry=sf['files'][sources[name].name];assert sha(sources[name])==(entry['sha256'] if isinstance(entry,dict) else entry)
    assert sha(sources['rules'])==vs['outputs']['rules.json']['sha256']
    pins={k:sha(p) for k,p in sources.items()}
    freeze={'before_query_values_and_generation':True,'source_hashes':pins,'code_sha256':sha(__file__),
            'protocol_sha256':sha(HERE/'GENERATION_PROTOCOL.txt'),'reference_protocol_sha256':sha(HERE/'REFERENCE_PROTOCOL.txt'),
            'generator_sha256':sha(TG/'generator.py'),'helper_sha256':vf['metric_helper_sha256'],
            'arms':list(ARMS),'queries':301,'reference_cpu_seconds':REF_CPU,'cosine_cpu_seconds':cosine_cpu,
            'query_export_cpu_with_allowance':qr['cpu_total_with_schema_allowance'],'controls':controls,
            'reference_and_generation_cpu_cap':1500,'global_cpu_cap':3600,'query_truth_or_structure_read':False,'gpu_used':False}
    save(HERE/'GENERATION_FREEZE.json',freeze);gen.cuts.guard=guard
    with np.load(sources['reference_metadata'],allow_pickle=False) as z:
        permutation=z['structure_permutation'];ref_mass=z['neutral_mass_measured'];ref_mass_ok=z['mass_context_ok'];domain=z['structure_domain_ok'];group_id=z['group_id']
    assert len(permutation)==52189 and np.array_equal(np.sort(permutation),np.arange(52189))
    np.save(DATA/'structure_permutation.npy',permutation.astype(np.int32),allow_pickle=False)
    permutation_raw_sha256=hashlib.sha256(permutation.astype('<i4').tobytes()).hexdigest()
    formulas={r['group']:{int(z):int(n) for z,n in r['formula_elements']} for r in rows(sources['reference_groups'])}
    parents={r['index']:r for r in rows(sources['parents'])};assert set(parents)==set(range(52189))
    for i,j in enumerate(permutation):
        if i!=j:assert parents[i]['key']!=parents[int(j)]['key'] and group_id[i]==group_id[j]
    with np.load(sources['query_spectra'],allow_pickle=False) as z:
        qi=z['identity'];prec=z['precursor'];adduct=z['adduct_id']
    with np.load(sources['query_metadata'],allow_pickle=False) as z:qdomain=z['domain_ok'];qrefcounts=z['compatible_reference_count']
    assert len(qdomain)==301 and set(map(int,qi))==set(range(301))
    observations=collections.defaultdict(list);query_errors={}
    for i,p,a in zip(qi,prec,adduct):
        i=int(i);a=int(a)
        if a<0 or a>=len(qr['adduct_order']):query_errors[i]='UNKNOWN_ADDUCT';continue
        observations[i].append({'precursor_mz':float(p),'adduct':qr['adduct_order'][a]})
    contexts={}
    for q in range(301):
        if not qdomain[q]:query_errors.setdefault(q,'QUERY_DOMAIN_INELIGIBLE')
        if q in query_errors:continue
        try:contexts[q]=gen.mass_context(observations[q])
        except gen.OutsideDomain as e:query_errors[q]=str(e)
    qbank=np.load(sources['bank_q'],mmap_mode='r',allow_pickle=False);rbank=np.load(sources['bank_r'],mmap_mode='r',allow_pickle=False)
    scores=np.load(sources['cos_scores'],mmap_mode='r',allow_pickle=False)
    assert len(qbank)==len(rbank)==len(scores) and np.isfinite(scores).all() and (np.diff(qbank)>=0).all()
    assert ((qbank>=0)&(qbank<301)).all() and ((rbank>=0)&(rbank<52189)).all()
    anchor_hash=[gen.digest('TG02|anchor|'+str(i)) for i in range(52189)]
    ranked={};effective=[];STATE['stage']='ranked_anchor_control_before_truth'
    with (DATA/'ranked_anchors.jsonl').open('x',encoding='utf-8') as out:
        for q in range(301):
            guard();lo=np.searchsorted(qbank,q,'left');hi=np.searchsorted(qbank,q,'right');refs=np.asarray(rbank[lo:hi]);vals=np.asarray(scores[lo:hi])
            assert len(refs)==len(set(map(int,refs)))
            if q in query_errors or len(refs)==0:
                cosrank=[];prior=[]
            else:
                cosrank=rank_top25(refs,vals,anchor_hash)
                prior_scores=np.where(ref_mass_ok[refs],-np.abs(ref_mass[refs]-contexts[q][1]),-np.inf)
                prior=rank_top25(refs,prior_scores,anchor_hash)
            ranked[q]={'COSINE_1TO1':cosrank,'GRAPH_ASSOC_CONTROL':cosrank,'PRIOR_MASS':prior}
            ids=[i for i,p in cosrank];mapped=[int(permutation[i]) for i in ids];changed=sum(i!=j for i,j in zip(ids,mapped))
            active=len(ids)==25 and changed>=13;effective.append(active)
            out.write(json.dumps({'query':q,'cos_ids':ids,'mapped_ids':mapped,
                                  'cos_priorities':[p for i,p in cosrank],'prior_ids':[i for i,p in prior],
                                  'prior_mass_priorities':[p for i,p in prior],'changed_count':changed,'effective':active,
                                  'compatible_bank_size':len(refs)},separators=(',',':'))+'\n')
    effectiveness={'queries_with_at_least13_changed_of25':sum(effective),'gate_pass':sum(effective)>=50,
                   'queries_total':301,'threshold_queries':50,'threshold_changed_of25':13,'measured_before_truth':True}
    save(HERE/'ANCHOR_CONTROL_FREEZE.json',{'ranked_anchors_sha256':sha(DATA/'ranked_anchors.jsonl'),
             'structure_permutation_sha256':permutation_raw_sha256,
             'structure_permutation_npy_sha256':sha(DATA/'structure_permutation.npy'),'graph_effectiveness':effectiveness,
             'query_truth_read':False,'before_product_generation':True})
    rules=read(sources['rules']);by_source=collections.defaultdict(list);fragments={};deltas={}
    for rule in rules:
        va,vb=rule['source_variable'],rule['target_variable'];by_source[va].append(rule)
        for v in (va,vb):
            if v not in fragments:fragments[v]=inv.inventory(v,True)
        a,qa=fragments[va];b,qb=fragments[vb];deltas[va,vb]=(inv.difference(b,a),qb-qa)
    metric_cache={};proposals={};graph_keys={};reconstructed={};cache_count=collections.Counter()
    metric_out=(DATA/'metric_cache.jsonl').open('x',encoding='utf-8',buffering=1)
    product_out=(DATA/'product_cache.jsonl').open('x',encoding='utf-8',buffering=1)
    def metric(text):
        if text not in metric_cache:
            metric_cache[text]=gen.metric_key.metric_key(text)
            metric_out.write(json.dumps({'smiles':text,'metric_key':metric_cache[text]},separators=(',',':'))+'\n')
        return metric_cache[text]
    def prepare_graph(j):
        if j in proposals:return
        graph_keys[j]=metric(parents[j]['parent']);assert graph_keys[j]==parents[j]['key'],'Reference metric contract mismatch'
        choices=[]
        for core,va in parents[j]['decompositions']:
            for rule in by_source.get(va,()):
                choices.append((-rule['frequency_train_pairs'],gen.digest(core+'|'+va+'|'+rule['target_variable']),core,rule))
        proposals[j]=sorted(choices,key=lambda r:(r[0],r[1]))
    def generate(q,arm):
        if q in query_errors:return [],query_errors[q],0,False,{}
        anchors=ranked[q][arm]
        if not anchors:return [],'NO_COMPATIBLE_REFERENCE',0,False,{}
        checked,_=contexts[q];products={};counts=collections.Counter();attempts=0;truncated=False
        for ordinal,(i,priority) in enumerate(anchors):
            guard();j=int(permutation[i]) if arm=='GRAPH_ASSOC_CONTROL' else i
            if not ref_mass_ok[i]:counts['REFERENCE_OBSERVED_MASS_INCONSISTENT']+=1;continue
            if not domain[j]:counts['STRUCTURE_OUTSIDE_DOMAIN']+=1;continue
            prepare_graph(j);comp=formulas[int(group_id[j])]
            for _,token,core,rule in proposals[j]:
                guard()
                if attempts>=4096:truncated=True;break
                attempts+=1;delta,charge=deltas[rule['source_variable'],rule['target_variable']]
                pred={(z,0):n for z,n in comp.items()}
                for k,v in delta.items():pred[k]=pred.get(k,0)+v
                pred={k:n for k,n in pred.items() if n}
                if charge or any(iso or n<0 for (z,iso),n in pred.items()):counts['PREFILTER_DOMAIN']+=1;continue
                expected={z:n for (z,iso),n in sorted(pred.items())}
                try:errs=[abs(gen.ion_mz(expected,a)-mz)/tol for a,mz,tol in checked]
                except gen.OutsideDomain as e:counts[str(e)]+=1;continue
                if max(errs)>1:counts['MASS_INCOMPATIBLE']+=1;continue
                ck=(j,token)
                if ck not in reconstructed:
                    try:text,actual,_=gen.neutral_inventory(gen.cuts.reconstruct(core,rule['target_variable']))
                    except gen.OutsideDomain as e:reconstructed[ck]=(None,str(e))
                    except (AssertionError,TimeoutError,MemoryError):raise
                    except Exception as e:reconstructed[ck]=(None,'RECONSTRUCTION_'+type(e).__name__)
                    else:
                        assert actual==expected;reconstructed[ck]=((text,actual,metric(text)),None)
                    value,reason=reconstructed[ck]
                    product_out.write(json.dumps({'structure_reference':j,'token':token,'smiles':value[0] if value else None,'reason':reason},separators=(',',':'))+'\n')
                    cache_count['new_reconstructions']+=1
                else:cache_count['reused_reconstructions']+=1
                value,reason=reconstructed[ck]
                if reason:counts[reason]+=1;continue
                text,actual,key=value;assert actual==expected
                assert all(abs(gen.ion_mz(dict(sorted(actual.items())),a)-mz)<=tol for a,mz,tol in checked)
                if key is None:counts['METRIC_UNKNOWN']+=1;continue
                if key==graph_keys[j]:counts['UNCHANGED_IDENTITY']+=1;continue
                ranking=(int(priority),max(errs),-rule['frequency_train_pairs']);h=gen.digest(key+'|'+text)
                path={'spectral_reference':i,'structure_reference':j,'anchor_rank':ordinal,'priority':priority,'core':core,
                      'Va':rule['source_variable'],'Vb':rule['target_variable'],'token':token,'product_smiles':text}
                path_id=(i,j,token)
                if key not in products:
                    products[key]={'metric_key':key,'smiles':text,'ranking_tuple':list(ranking),'anchor_rank':ordinal,
                                   'presentation_hash':h,'paths':{path_id:path}}
                else:
                    product=products[key];product['paths'][path_id]=path
                    if (ranking,h)<(tuple(product['ranking_tuple']),product['presentation_hash']):
                        product.update(smiles=text,ranking_tuple=list(ranking),anchor_rank=ordinal,presentation_hash=h)
            if truncated:break
        ordered=sorted(products.values(),key=lambda p:(tuple(p['ranking_tuple']),p['presentation_hash']))
        counts['VALID_PRODUCTS_BEYOND_CAP']=max(0,len(ordered)-25)
        for p in ordered:p['paths']=[p['paths'][k] for k in sorted(p['paths'])]
        return ordered[:25],None if ordered else 'NO_VALID_GENERATED_PRODUCT',attempts,truncated,dict(counts)
    STATE['stage']='generate_all301_no_truth';totals=collections.Counter();abstentions=collections.Counter();changed_products=0
    with (DATA/'products.jsonl').open('x',encoding='utf-8',buffering=1) as out:
        for q in range(301):
            keys={}
            for arm in ARMS:
                guard();products,abstention,attempts,truncated,counts=generate(q,arm);keys[arm]={p['metric_key'] for p in products}
                rec={'arm':arm,'query':q,'products':products,'abstention':abstention,'attempts':attempts,'truncated':truncated,'counts':counts}
                out.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n');STATE['records']+=1
                totals[arm+'_products']+=len(products);totals[arm+'_truncated']+=truncated
                if abstention:abstentions[arm+'|'+abstention]+=1
            changed_products+=keys['COSINE_1TO1']!=keys['GRAPH_ASSOC_CONTROL'];STATE['queries_completed']=q+1
            if (q+1)%10==0:save(HERE/'GENERATION_PROGRESS.json',{**STATE,'cpu_seconds':time.process_time()-CPU0})
    metric_out.close();product_out.close();assert STATE['records']==903
    np.save(DATA/'query_indices.npy',np.arange(301,dtype=np.int32),allow_pickle=False)
    for name,p in sources.items():assert sha(p)==pins[name]
    assert sha(__file__)==freeze['code_sha256'] and sha(HERE/'GENERATION_PROTOCOL.txt')==freeze['protocol_sha256'];guard()
    files={name:{'sha256':sha(DATA/name),'bytes':(DATA/name).stat().st_size} for name in
           ('products.jsonl','query_indices.npy','metric_cache.jsonl','ranked_anchors.jsonl','structure_permutation.npy')}
    elapsed=time.process_time()-CPU0;global_cpu=REF_CPU+elapsed+cosine_cpu+qr['cpu_total_with_schema_allowance']
    seal={'status':'COMPLETE_PRODUCTS_NO_QUERY_TRUTH','files':files,'queries':301,'records':903,'arms':list(ARMS),
          'query_export_summary_sha256':pins['query_export_summary'],'query_ids_sha256':pins['query_ids'],
          'query_metadata_sha256':pins['query_metadata'],'reference_manifest_sha256':pins['reference_manifest'],
          'structure_permutation_sha256':permutation_raw_sha256,
          'cos_scores_freeze_sha256':pins['cos_scores_freeze'],'cos_summary_sha256':pins['cos_summary'],'helper_sha256':vf['metric_helper_sha256'],
          'code_sha256':freeze['code_sha256'],'protocol_sha256':freeze['protocol_sha256'],
          'phase2_freeze_sha256':sha(HERE/'GENERATION_FREEZE.json'),'graph_effectiveness':effectiveness,
          'measured_phase_cpu_seconds':global_cpu,'query_structures_or_truth_read':False}
    save(HERE/'PRODUCTS_FREEZE.json',seal)
    result={'status':seal['status'],'queries':301,'records':903,'totals':dict(totals),'abstentions':dict(abstentions),
            'graph_effectiveness':effectiveness,'queries_with_changed_product_set':changed_products,'cache':dict(cache_count),
            'cpu_seconds':elapsed,'cpu_seconds_this_worker':elapsed,'reference_cpu_seconds':REF_CPU,'refs_plus_generation_cpu_seconds':REF_CPU+elapsed,
            'cosine_cpu_seconds':cosine_cpu,'query_export_cpu_with_allowance':qr['cpu_total_with_schema_allowance'],
            'measured_phase_cpu_seconds':global_cpu,'wall_seconds':time.monotonic()-WALL0,'memory':limits.memory(),
            'products_freeze_sha256':sha(HERE/'PRODUCTS_FREEZE.json'),'query_structures_or_truth_read':False,'gpu_used':False,'cloud_usd':0}
    save(HERE/'GENERATION_SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        result={**STATE,'status':'INCOMPLETE_UNKNOWN_NO_EVALUATION','error_type':type(e).__name__,
                'cpu_seconds':time.process_time()-CPU0,'reference_cpu_seconds':REF_CPU,
                'refs_plus_generation_cpu_seconds':REF_CPU+time.process_time()-CPU0,'partial_caches_preserved':True,
                'query_structures_or_truth_read':False,'gpu_used':False}
        save(HERE/'GENERATION_SUMMARY.json',result);print(json.dumps(result),flush=True);raise
