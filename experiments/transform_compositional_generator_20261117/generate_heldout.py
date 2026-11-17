"""Prospective TG01 composition with fixed COS selector; no heldout truth decoding."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import collections,ctypes,hashlib,json,math,re,sys
from pathlib import Path
import numpy as np
from rdkit import Chem,rdBase
import generator as gen

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
TS3=ROOT/'experiments/structural_transform_multiadduct_20261117';BUNDLE=TS3/'data/bundle'
MODEL=ROOT/'experiments/structural_transform_model_20261117'
HELPER_SHA='1e0382afba554c23d35771205ae1c35976617ceee32c9d2ab639e3013d883681'
BUNDLE_SHA='29c8269685e7877077e4e8c5800a6256d2e0091ca5e97d24651fff28ad165cfd'
ARMS=('COSINE_1TO1','MASS_ACQUISITION','ASSOCIATION_CONTROL','PRIOR_MASS','FULL')
PRIOR=0.;STATE={'stage':'initializing','completed_records':0,'completed_queries':0}
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)

def guard():
    if PRIOR+time.process_time()-CPU0+150+10>=1800:raise TimeoutError('TG01 global1800CPU budget')

def lines(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():yield json.loads(line)

def inventory(text,dummy=False):
    mol=Chem.MolFromSmiles(text)
    if mol is None:raise ValueError('Inventory parse failure')
    if dummy:assert sum(a.GetAtomicNum()==0 for a in mol.GetAtoms())==1
    mol=Chem.AddHs(mol);counts=collections.Counter();charge=0
    for a in mol.GetAtoms():
        charge+=a.GetFormalCharge();z=a.GetAtomicNum()
        if z==0:
            assert dummy and a.GetDegree()==1 and a.GetIsotope()==1;continue
        counts[z,a.GetIsotope()]+=1
    return dict(counts),charge

def difference(a,b):return {k:a.get(k,0)-b.get(k,0) for k in set(a)|set(b) if a.get(k,0)!=b.get(k,0)}

def prepare_deltas(rules):
    fragments={};deltas={};full={}
    for rule in rules:
        for v in (rule['source_variable'],rule['target_variable']):
            if v not in fragments:fragments[v]=inventory(v,True)
        va,vb=rule['source_variable'],rule['target_variable'];a,qa=fragments[va];b,qb=fragments[vb]
        deltas[va,vb]=(difference(b,a),qb-qa)
    verified=0
    for record in lines(DATA/'certificates.jsonl'):
        guard();core,va,vb=record['core'],record['source_variable'],record['target_variable']
        source=gen.cuts.reconstruct(core,va);target=gen.cuts.reconstruct(core,vb)
        for text in (source,target):
            if text not in full:full[text]=inventory(text)
        a,qa=full[source];b,qb=full[target]
        assert deltas[va,vb]==(difference(b,a),qb-qa),'TRAIN composition delta mismatch: abort before heldout'
        verified+=1
    assert verified==4756
    # Exact prefilter fixture, independent of any heldout structure.
    va,vb='[1*]O','[1*]N';a,qa=inventory(va,True);b,qb=inventory(vb,True)
    source=gen.cuts.reconstruct('[1*]CCCCCCCCCC',va);target=gen.cuts.reconstruct('[1*]CCCCCCCCCC',vb)
    s,qs=inventory(source);t,qt=inventory(target)
    assert difference(b,a)==difference(t,s) and qb-qa==qt-qs
    return deltas,{'train_certificates_validated':verified,'distinct_fragment_inventories':len(fragments),
                   'full_train_parents_validated':len(full),'toy_delta_matches_reconstruction':True,
                   'rules_with_nonzero_charge_delta':sum(bool(q) for d,q in deltas.values()),
                   'rules_involving_explicit_isotopes':sum(any(iso for z,iso in fragments[va][0]) or any(iso for z,iso in fragments[vb][0]) for va,vb in deltas)}

def rank_anchors(refs,scores):
    ordered=sorted(zip(map(int,refs),map(float,scores)),key=lambda r:(-r[1],gen.digest('TG01|anchor|'+str(r[0]))))
    ranked=[];priority=-1;anchor_score=None
    for idx,score in ordered:
        if anchor_score is None or (math.isfinite(score) and abs(score-anchor_score)>1e-7) or (math.isfinite(score)!=math.isfinite(anchor_score)):
            priority+=1;anchor_score=score
        ranked.append((idx,priority))
    ranked.sort(key=lambda r:(r[1],gen.digest('TG01|anchor|'+str(r[0]))))
    return ranked[:25],len(ranked)>25

def main():
    global PRIOR
    assert rdBase.rdkitVersion=='2026.03.3';controls=limits.resource_limits()
    if controls['original_mask']&4:
        k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p
        k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        assert k.SetProcessAffinityMask(k.GetCurrentProcess(),4);controls['logical_cpu']=2
    assert not (HERE/'PHASE2_FREEZE.json').exists(),'Preserve attempt/caches/budget'
    vocab=read(HERE/'SUMMARY.json');assert vocab['status']=='READY_TRAIN_VOCAB_AND_TOYS_NO_HELDOUT_GENERATION'
    PRIOR=vocab['cpu_seconds'];vf=read(HERE/'FREEZE.json')
    assert sha(HERE/'FREEZE.json')==vocab['freeze_sha256']
    assert sha(HERE/'generator.py')==vf['generator_sha256'] and sha(ROOT/'tools/metric_key.py')==HELPER_SHA
    for name,entry in vocab['outputs'].items():assert sha(DATA/name)==entry['sha256']
    assert sha(BUNDLE/'bundle_manifest.json')==BUNDLE_SHA
    bm=read(BUNDLE/'bundle_manifest.json');cs=read(TS3/'SUMMARY.json');sf=read(MODEL/'attempt02/SCORES_FREEZE.json')
    assert cs['gate_pass'] and sha(TS3/'SUMMARY.json')==bm['source_gate_summary_sha256']
    assert read(MODEL/'attempt02/TRAIN_SUMMARY.json')['status']=='COMPLETE_ALL_ARMS_AND_SCORES'
    sources={'rules':DATA/'rules.json','certificates':DATA/'certificates.jsonl',
             'identity_metadata':BUNDLE/'identity_metadata.npz','spectra':BUNDLE/'spectra.npz',
             'parent_cache':TS3/'data/parents.jsonl','census_summary':TS3/'SUMMARY.json',
             'bundle_manifest':BUNDLE/'bundle_manifest.json','scores_freeze':MODEL/'attempt02/SCORES_FREEZE.json',
             'bank_q':MODEL/'data/bank_q.npy','bank_r':MODEL/'data/bank_r.npy'}
    for name in ('identity_metadata','spectra'):assert sha(sources[name])==bm['files'][name+'.npz']['sha256']
    assert sha(sources['parent_cache'])==cs['outputs']['parents.jsonl']
    for name in ('bank_q','bank_r'):assert sha(sources[name])==sf[name+'_sha256']
    for arm in ARMS:
        if arm=='PRIOR_MASS':continue
        path=MODEL/'data'/(arm+'_scores.npy');assert sha(path)==sf['files'][path.name];sources[arm]=path
    pins={k:sha(p) for k,p in sources.items()}
    freeze={'before_heldout_generation':True,'source_hashes':pins,'code_sha256':sha(__file__),
            'generator_sha256':sha(HERE/'generator.py'),'protocol_sha256':sha(HERE/'PHASE2_PROTOCOL.txt'),
            'helper_sha256':HELPER_SHA,'prior_cpu_seconds':PRIOR,'phase_cap_cpu_seconds':1800,
            'eval_audit_reserved':150,'margin_reserved':10,'controls':controls,'arms':list(ARMS),
            'query_structures_or_truth_read':False,'gpu_used':False}
    save(HERE/'PHASE2_FREEZE.json',freeze);gen.cuts.guard=guard
    rules=read(DATA/'rules.json');deltas,delta_check=prepare_deltas(rules)
    save(HERE/'DELTA_CHECK.json',{**delta_check,'status':'PASS','before_anchor_generation':True})
    by_source=collections.defaultdict(list)
    for r in rules:by_source[r['source_variable']].append(r)
    with np.load(sources['identity_metadata'],allow_pickle=False) as z:
        roles=z['role'];queries=z['evaluation_queries'];split=z['split']
    assert len(queries)==186 and (roles[queries]==2).all() and (split[queries]==1).all()
    query_set=set(map(int,queries));anchor_set=set(map(int,np.flatnonzero(roles==1)))
    qbank=np.load(sources['bank_q'],allow_pickle=False);rbank=np.load(sources['bank_r'],allow_pickle=False)
    assert set(map(int,qbank))==query_set and set(map(int,rbank))<=anchor_set and len(qbank)==len(rbank)
    scores={arm:np.load(sources[arm],allow_pickle=False) for arm in ARMS if arm!='PRIOR_MASS'}
    assert all(len(v)==len(qbank) and np.isfinite(v).all() for v in scores.values())
    with np.load(sources['spectra'],allow_pickle=False) as z:
        ids=z['identity'];precursors=z['precursor'];adduct_ids=z['adduct_id']
    observations=collections.defaultdict(list)
    for identity,precursor,adduct in zip(ids,precursors,adduct_ids):
        i=int(identity)
        if i in query_set or i in anchor_set:
            observations[i].append({'precursor_mz':float(precursor),'adduct':bm['adduct_order'][int(adduct)]})
    contexts={};context_error={}
    for i,obs in observations.items():
        try:contexts[i]=gen.mass_context(obs)
        except gen.OutsideDomain as e:context_error[i]=str(e)
    parents={};suffix=re.compile(rb',"index":([0-9]+),"key":"[A-Z]{14}"}\s*$')
    for raw in sources['parent_cache'].open('rb'):
        guard();m=suffix.search(raw);assert m is not None;i=int(m.group(1))
        if i not in anchor_set:continue
        record=json.loads(raw);assert record['index']==i and record['status']=='COMPLETE'
        parents[i]=record
    assert set(parents)==anchor_set
    proposals={};anchor_info={};reconstructed={};metric_cache={};cache_counters=collections.Counter()
    cache_out=(DATA/'metric_cache.jsonl').open('x',encoding='utf-8',buffering=1)
    product_cache_out=(DATA/'product_cache.jsonl').open('x',encoding='utf-8',buffering=1)
    def key_for(text):
        if text not in metric_cache:
            metric_cache[text]=gen.metric_key.metric_key(text)
            cache_out.write(json.dumps({'smiles':text,'metric_key':metric_cache[text]},separators=(',',':'))+'\n')
        return metric_cache[text]
    def prepare_anchor(i):
        if i in anchor_info:return anchor_info[i]
        if i in context_error:anchor_info[i]=(None,context_error[i]);return anchor_info[i]
        try:
            text,comp,mass=gen.neutral_inventory(parents[i]['parent']);key=key_for(text)
            if key is None:raise gen.OutsideDomain('ANCHOR_METRIC_UNKNOWN')
            choices=[]
            for core,va in parents[i]['decompositions']:
                for rule in by_source.get(va,()):
                    choices.append((-rule['frequency_train_pairs'],gen.digest(core+'|'+va+'|'+rule['target_variable']),core,rule))
            proposals[i]=sorted(choices,key=lambda x:(x[0],x[1]));anchor_info[i]=((text,comp,mass,key),None)
        except gen.OutsideDomain as e:anchor_info[i]=(None,str(e))
        return anchor_info[i]
    def generate_one(q,ordered):
        counts=collections.Counter();attempts=0;truncated=False;products={}
        if q in context_error:return [],context_error[q],attempts,truncated,dict(counts)
        checked,_=contexts[q]
        for ordinal,(i,priority) in enumerate(ordered):
            guard();info,error=prepare_anchor(i)
            if error:counts[error]+=1;continue
            _,comp,_,anchor_key=info
            for _,token,core,rule in proposals[i]:
                guard()
                if attempts>=4096:truncated=True;break
                attempts+=1;delta,dcharge=deltas[rule['source_variable'],rule['target_variable']]
                predicted={(z,0):n for z,n in comp.items()}
                for k,v in delta.items():predicted[k]=predicted.get(k,0)+v
                predicted={k:n for k,n in predicted.items() if n}
                if dcharge:counts['PREFILTER_NET_CHARGE']+=1;continue
                if any(iso for z,iso in predicted):counts['PREFILTER_EXPLICIT_ISOTOPE']+=1;continue
                if any(n<0 for n in predicted.values()):counts['PREFILTER_NEGATIVE_COMPOSITION']+=1;continue
                pred_plain={z:n for (z,iso),n in sorted(predicted.items())}
                try:errs=[abs(gen.ion_mz(pred_plain,a)-mz)/tol for a,mz,tol in checked]
                except gen.OutsideDomain as e:counts[str(e)]+=1;continue
                if max(errs)>1:counts['MASS_INCOMPATIBLE']+=1;continue
                ck=(i,token)
                if ck not in reconstructed:
                    try:
                        text=gen.cuts.reconstruct(core,rule['target_variable'])
                        text,actual,mass=gen.neutral_inventory(text)
                    except gen.OutsideDomain as e:reconstructed[ck]=(None,str(e))
                    except (AssertionError,TimeoutError,MemoryError):raise
                    except Exception as e:reconstructed[ck]=(None,'RECONSTRUCTION_'+type(e).__name__)
                    else:
                        assert actual==pred_plain,'Predicted inventory differs: stop, never silently discard'
                        reconstructed[ck]=((text,actual,key_for(text)),None)
                    value,reason=reconstructed[ck]
                    product_cache_out.write(json.dumps({'anchor':i,'token':token,'smiles':value[0] if value else None,'reason':reason},separators=(',',':'))+'\n')
                    cache_counters['reconstructions_new']+=1
                else:cache_counters['reconstructions_reused']+=1
                value,reason=reconstructed[ck]
                if reason:counts[reason]+=1;continue
                text,actual,key=value;assert actual==pred_plain
                final_errors=[abs(gen.ion_mz(dict(sorted(actual.items())),a)-mz)/tol for a,mz,tol in checked]
                assert max(final_errors)<=1 and max(abs(a-b) for a,b in zip(errs,final_errors))<1e-10
                if key is None:counts['PRODUCT_METRIC_UNKNOWN']+=1;continue
                if key==anchor_key:counts['UNCHANGED_IDENTITY']+=1;continue
                rank=(int(priority),max(errs),-int(rule['frequency_train_pairs']));h=gen.digest(key+'|'+text)
                p={'metric_key':key,'smiles':text,'ranking_tuple':list(rank),'anchor_rank':ordinal,'presentation_hash':h}
                if key not in products or (rank,h)<(tuple(products[key]['ranking_tuple']),products[key]['presentation_hash']):products[key]=p
            if truncated:break
        ordered_products=sorted(products.values(),key=lambda p:(tuple(p['ranking_tuple']),p['presentation_hash']))
        counts['VALID_PRODUCTS_BEYOND_CAP']=max(0,len(ordered_products)-25)
        return ordered_products[:25],None if ordered_products else 'NO_VALID_GENERATED_PRODUCT',attempts,truncated,dict(counts)
    # Synthetic cache equivalence, isolated from the learned TRAIN dictionary and real queries.
    toy_source='CCCCCCCCCCO';toy_target='CCCCCCCCCCN';toy_rule={'source_variable':'[1*]O','target_variable':'[1*]N','frequency_train_pairs':2}
    _,toy_comp,_=gen.neutral_inventory(toy_target)
    toy_obs=[{'adduct':a,'precursor_mz':gen.ion_mz(toy_comp,a)} for a in gen.ADDUCTS]
    saved_sources=by_source;by_source={toy_rule['source_variable']:[toy_rule]}
    toy_pair=(toy_rule['source_variable'],toy_rule['target_variable']);saved_delta=deltas.get(toy_pair)
    ta,tqa=inventory(toy_pair[0],True);tb,tqb=inventory(toy_pair[1],True);deltas[toy_pair]=(difference(tb,ta),tqb-tqa)
    parents[-1]=gen.cuts.describe(toy_source);contexts[-2]=gen.mass_context(toy_obs)
    first=generate_one(-2,[(-1,0)]);second=generate_one(-2,[(-1,0)])
    plain=gen.generate([{'smiles':toy_source}],toy_obs,[toy_rule],guard=guard)
    assert first[0]==second[0] and [p['metric_key'] for p in first[0]]==[p['metric_key'] for p in plain['products']]
    assert len(first[0])==1 and first[0][0]['smiles']==gen.cuts.canonical(toy_target)[0]
    by_source=saved_sources
    if saved_delta is None:del deltas[toy_pair]
    else:deltas[toy_pair]=saved_delta
    del parents[-1],contexts[-2],proposals[-1],anchor_info[-1]
    for ck in [k for k in reconstructed if k[0]==-1]:del reconstructed[ck]
    cache_counters.clear()
    save(HERE/'PHASE2_TOYS.json',{'status':'PASS','cached_uncached_products_equal':True,'before_heldout_generation':True})
    STATE['stage']='generate_five_arms_no_truth';abstentions=collections.Counter();totals=collections.Counter()
    with (DATA/'products.jsonl').open('x',encoding='utf-8',buffering=1) as out:
        for q in sorted(query_set):
            guard();indices=np.flatnonzero(qbank==q);refs=rbank[indices]
            for arm in ARMS:
                if arm=='PRIOR_MASS':
                    values=[-abs(contexts[q][1]-contexts[int(i)][1]) if q in contexts and int(i) in contexts else -math.inf for i in refs]
                else:values=scores[arm][indices]
                ranked,anchor_cut=rank_anchors(refs,values)
                products,abstention,attempts,truncated,counts=generate_one(q,ranked)
                rec={'arm':arm,'query':q,'products':products,'abstention':abstention,'attempts':attempts,
                     'truncated':truncated,'anchor_bank_exceeds_25':anchor_cut,'counts':counts}
                out.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n')
                STATE['completed_records']+=1;totals[arm+'_products']+=len(products);totals[arm+'_truncated']+=truncated
                if abstention:abstentions[arm+'|'+abstention]+=1
            STATE['completed_queries']+=1
            if STATE['completed_queries']%10==0:save(HERE/'GENERATION_PROGRESS.json',{**STATE,'cpu_seconds':time.process_time()-CPU0})
    cache_out.close();product_cache_out.close();assert STATE['completed_records']==930
    np.save(DATA/'query_indices.npy',np.asarray(sorted(query_set),np.int32),allow_pickle=False)
    for name,p in sources.items():assert sha(p)==pins[name]
    assert sha(__file__)==freeze['code_sha256'] and sha(HERE/'PHASE2_PROTOCOL.txt')==freeze['protocol_sha256'];guard()
    files={name:{'bytes':(DATA/name).stat().st_size,'sha256':sha(DATA/name)} for name in ('products.jsonl','query_indices.npy','metric_cache.jsonl')}
    elapsed=time.process_time()-CPU0
    seal={'status':'COMPLETE_PRODUCTS_NO_QUERY_TRUTH','files':files,'arms':list(ARMS),'queries':186,'records':930,
          'helper_sha256':HELPER_SHA,'bundle_manifest_sha256':BUNDLE_SHA,
          'source_identities_sha256':cs['outputs']['identities.jsonl'],
          'identity_metadata_sha256':bm['files']['identity_metadata.npz']['sha256'],
          'code_sha256':freeze['code_sha256'],'protocol_sha256':freeze['protocol_sha256'],
          'phase2_freeze_sha256':sha(HERE/'PHASE2_FREEZE.json'),'measured_phase_cpu_seconds':PRIOR+elapsed,
          'query_structures_or_truth_read':False}
    save(HERE/'PRODUCTS_FREEZE.json',seal)
    result={'status':seal['status'],'records':930,'queries':186,'totals':dict(totals),'abstentions':dict(abstentions),
            'anchor_structures_decoded':len(parents),'rule_delta_checks':delta_check,'cache':dict(cache_counters),
            'cpu_seconds':elapsed,'prior_phase_cpu_seconds':PRIOR,'measured_phase_cpu_seconds':PRIOR+elapsed,
            'wall_seconds':time.monotonic()-WALL0,'memory':limits.memory(),'products_freeze_sha256':sha(HERE/'PRODUCTS_FREEZE.json'),
            'query_structures_or_truth_read':False,'gpu_used':False,'cloud_usd':0}
    save(HERE/'GENERATION_SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        result={**STATE,'status':'INCOMPLETE_UNKNOWN_NO_EVALUATION','error_type':type(e).__name__,
                'cpu_seconds':time.process_time()-CPU0,'prior_phase_cpu_seconds':PRIOR,
                'measured_phase_cpu_seconds':PRIOR+time.process_time()-CPU0,'partial_caches_preserved':True,
                'query_structures_or_truth_read':False,'gpu_used':False}
        save(HERE/'GENERATION_SUMMARY.json',result);print(json.dumps(result),flush=True);raise
