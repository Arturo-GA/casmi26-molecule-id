"""PJ01 component-isolated FIT vocabulary and paired product ambiguity census."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import collections,ctypes,hashlib,importlib.util,json,re,sys
from pathlib import Path
import numpy as np
from rdkit import rdBase
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
TG=ROOT/'experiments/transform_compositional_generator_20261117'
TS3=ROOT/'experiments/structural_transform_multiadduct_20261117'
VIEWS=ROOT/'experiments/product_judge_train_views_20261117'
sys.path.insert(0,str(TG));import generator as gen
spec=importlib.util.spec_from_file_location('tg01_inventory',TG/'generate_heldout.py');inv=importlib.util.module_from_spec(spec);spec.loader.exec_module(inv)
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
PRIOR=2.015625;STATE={'stage':'initializing','cases_completed':0}

def guard():
    if time.process_time()-CPU0+PRIOR+150+10>=1800:raise TimeoutError('PJ01 phase cap')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)

def objects(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():yield json.loads(line)

def main():
    assert rdBase.rdkitVersion=='2026.03.3';controls=limits.resource_limits()
    if controls['original_mask']&4:
        k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p
        k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        assert k.SetProcessAffinityMask(k.GetCurrentProcess(),4);controls['logical_cpu']=2
    assert not (HERE/'FREEZE.json').exists(),'Preserve attempt and resources'
    DATA.mkdir(exist_ok=True);vr=read(VIEWS/'SUMMARY.json');tr=read(TG/'SUMMARY.json');ts=read(TS3/'SUMMARY.json')
    assert vr['status']=='COMPLETE_TRAIN_ONLY_NUMERICAL_VIEWS' and vr['cpu_total_with_schema_allowance']==PRIOR
    assert sha(VIEWS/'FREEZE.json')==vr['freeze_sha256']
    tf=read(TG/'FREEZE.json');assert sha(TG/'FREEZE.json')==tr['freeze_sha256']
    assert sha(TG/'generator.py')==tf['generator_sha256']
    assert sha(ROOT/'tools/metric_key.py')==tf['metric_helper_sha256']
    # Inventory helpers are pure; pin their frozen TG01 phase2 provenance, never execute its main.
    pf=read(TG/'PHASE2_FREEZE.json');assert sha(TG/'generate_heldout.py')==pf['code_sha256']
    sources={'views_summary':VIEWS/'SUMMARY.json','views_freeze':VIEWS/'FREEZE.json',
             'tg_summary':TG/'SUMMARY.json','tg_freeze':TG/'FREEZE.json','tg_phase2_freeze':TG/'PHASE2_FREEZE.json',
             'certificates':TG/'data/certificates.jsonl','parents':TS3/'data/parents.jsonl','ts03_summary':TS3/'SUMMARY.json'}
    for name,e in vr['files'].items():
        path=VIEWS/'data'/name;assert sha(path)==e['sha256'];sources[name]=path
    assert sha(sources['parents'])==ts['outputs']['parents.jsonl']
    assert sha(sources['certificates'])==tr['outputs']['certificates.jsonl']['sha256']
    pins={k:sha(p) for k,p in sources.items()}
    freeze={'before_new_case_values':True,'source_hashes':pins,'code_sha256':sha(__file__),
            'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'generator_sha256':sha(TG/'generator.py'),
            'inventory_helpers_sha256':sha(TG/'generate_heldout.py'),'controls':controls,
            'prior_cpu_with_allowance':PRIOR,'phase_cpu_cap':1800,'audit_reserved':150,'margin_reserved':10,
            'tag':'PJ01','tg01_186_queries_or_outcomes_used':False,'gpu_used':False}
    save(HERE/'FREEZE.json',freeze);gen.cuts.guard=guard
    with np.load(sources['train_labels.npz'],allow_pickle=False) as z:pairs=z['positive_pairs'];pair_comp=z['pair_component']
    with np.load(sources['identity_metadata.npz'],allow_pickle=False) as z:global_ids=z['global_identity'];components=z['component']
    assert len(pairs)==1958 and len(global_ids)==3043
    component={int(i):int(c) for i,c in zip(global_ids,components)}
    fold={c:('validation' if int.from_bytes(hashlib.sha256(('PJ01|component|'+str(c)).encode()).digest(),'big')%5==0 else 'fit') for c in set(component.values())}
    for (a,b),c in zip(pairs,pair_comp):assert component[int(a)]==component[int(b)]==int(c)
    fit_pair_ids={p for p,c in enumerate(pair_comp) if fold[int(c)]=='fit'}
    save(DATA/'partition.json',{'tag':'PJ01','components':{str(c):r for c,r in fold.items()},
                              'fit_pair_indices':sorted(fit_pair_ids),'validation_pair_indices':sorted(set(range(len(pairs)))-fit_pair_ids)})
    rule_support=collections.defaultdict(set);fragments={};deltas={};checked=0
    pattern=re.compile(rb'"pair_index":([0-9]+),')
    STATE['stage']='fit_only_vocabulary'
    with sources['certificates'].open('rb') as f:
        for raw in f:
            guard();m=pattern.search(raw);assert m is not None;p=int(m.group(1))
            if p not in fit_pair_ids:continue
            r=json.loads(raw);va,vb=r['source_variable'],r['target_variable']
            assert component[r['source_index']]==component[r['target_index']] and fold[component[r['source_index']]]=='fit'
            rule_support[va,vb].add((r['source_index'],r['target_index']))
            for v in (va,vb):
                if v not in fragments:fragments[v]=inv.inventory(v,True)
            a,qa=fragments[va];b,qb=fragments[vb];delta=(inv.difference(b,a),qb-qa)
            src=gen.cuts.reconstruct(r['core'],va);tgt=gen.cuts.reconstruct(r['core'],vb)
            sa,sq=inv.inventory(src);ta,tq=inv.inventory(tgt)
            assert delta==(inv.difference(ta,sa),tq-sq);deltas[va,vb]=delta;checked+=1
    rules=[{'Va':va,'Vb':vb,'frequency':len(s)} for (va,vb),s in sorted(rule_support.items())]
    save(DATA/'fit_rules.json',rules)
    by_source=collections.defaultdict(list)
    for r in rules:by_source[r['Va']].append(r)
    desired=set(map(int,global_ids));parents={};suffix=re.compile(rb',"index":([0-9]+),"key":"[A-Z]{14}"}\s*$')
    for raw in sources['parents'].open('rb'):
        guard();m=suffix.search(raw);assert m is not None;i=int(m.group(1))
        if i not in desired:continue
        r=json.loads(raw);assert r['index']==i and r['status']=='COMPLETE';parents[i]=r
    assert set(parents)==desired
    with np.load(sources['views.npz'],allow_pickle=False) as z:
        ids=z['identity'];prec=z['precursor'];adduct=z['adduct_id']
    observations=collections.defaultdict(list)
    for i,p,a in zip(ids,prec,adduct):observations[int(i)].append({'precursor_mz':float(p),'adduct':vr['adduct_order'][int(a)]})
    assert set(observations)==desired
    contexts={};errors={}
    for i,obs in observations.items():
        try:contexts[i]=gen.mass_context(obs)
        except gen.OutsideDomain as e:errors[i]=str(e)
    anchor_info={};proposals={};reconstructed={};metric_cache={};cache_count=collections.Counter()
    cache_out=(DATA/'metric_cache.jsonl').open('x',encoding='utf-8',buffering=1)
    def metric(text):
        if text not in metric_cache:
            metric_cache[text]=gen.metric_key.metric_key(text)
            cache_out.write(json.dumps({'smiles':text,'metric_key':metric_cache[text]},separators=(',',':'))+'\n')
        return metric_cache[text]
    def prepare_anchor(i):
        if i in anchor_info:return anchor_info[i]
        if i in errors:anchor_info[i]=(None,errors[i]);return anchor_info[i]
        try:
            text,comp,mass=gen.neutral_inventory(parents[i]['parent']);key=metric(text)
            if key is None:raise gen.OutsideDomain('ANCHOR_METRIC_UNKNOWN')
            options=[]
            for core,va in parents[i]['decompositions']:
                for rule in by_source.get(va,()):
                    token=gen.digest(core+'|'+va+'|'+rule['Vb']);options.append((-rule['frequency'],token,core,rule))
            proposals[i]=sorted(options,key=lambda x:(x[0],x[1]));anchor_info[i]=((text,comp,key),None)
        except gen.OutsideDomain as e:anchor_info[i]=(None,str(e))
        return anchor_info[i]
    def generate(anchor,target):
        # No target structure/key is read or passed into this routine.
        if target in errors:return [],errors[target],0,False,{}
        info,error=prepare_anchor(anchor)
        if error:return [],error,0,False,{}
        _,comp,anchor_key=info;checked_obs,_=contexts[target];products={};counts=collections.Counter();attempts=0;truncated=False
        for _,token,core,rule in proposals[anchor]:
            guard()
            if attempts>=4096:truncated=True;break
            attempts+=1;delta,charge=deltas[rule['Va'],rule['Vb']];pred={(z,0):n for z,n in comp.items()}
            for k,v in delta.items():pred[k]=pred.get(k,0)+v
            pred={k:n for k,n in pred.items() if n}
            if charge or any(iso or n<0 for (z,iso),n in pred.items()):counts['PREFILTER_DOMAIN']+=1;continue
            expected={z:n for (z,iso),n in sorted(pred.items())}
            try:errs=[abs(gen.ion_mz(expected,a)-mz)/tol for a,mz,tol in checked_obs]
            except gen.OutsideDomain as e:counts[str(e)]+=1;continue
            if max(errs)>1:counts['MASS_INCOMPATIBLE']+=1;continue
            ck=(anchor,token)
            if ck not in reconstructed:
                try:text,actual,_=gen.neutral_inventory(gen.cuts.reconstruct(core,rule['Vb']))
                except gen.OutsideDomain as e:reconstructed[ck]=(None,str(e))
                except (AssertionError,TimeoutError,MemoryError):raise
                except Exception as e:reconstructed[ck]=(None,'RECONSTRUCTION_'+type(e).__name__)
                else:
                    assert actual==expected;reconstructed[ck]=((text,actual,metric(text)),None)
                cache_count['new_reconstructions']+=1
            else:cache_count['reused_reconstructions']+=1
            value,reason=reconstructed[ck]
            if reason:counts[reason]+=1;continue
            text,actual,key=value;assert actual==expected
            assert all(abs(gen.ion_mz(dict(sorted(actual.items())),a)-mz)<=tol for a,mz,tol in checked_obs)
            if key is None:counts['PRODUCT_METRIC_UNKNOWN']+=1;continue
            if key==anchor_key:counts['UNCHANGED_IDENTITY']+=1;continue
            score=(0,max(errs),-rule['frequency']);h=gen.digest(key+'|'+text)
            path={'core':core,'Va':rule['Va'],'Vb':rule['Vb'],'token':token,'product_smiles':text,'frequency':rule['frequency']}
            if key not in products:
                products[key]={'metric_key':key,'smiles':text,'ranking_tuple':list(score),'mass_error':max(errs),
                               'frequency':rule['frequency'],'presentation_hash':h,'paths':{token:path}}
            else:
                p=products[key];p['paths'][token]=path
                if (score,h)<(tuple(p['ranking_tuple']),p['presentation_hash']):
                    p.update(smiles=text,ranking_tuple=list(score),mass_error=max(errs),frequency=rule['frequency'],presentation_hash=h)
        ordered=sorted(products.values(),key=lambda p:(tuple(p['ranking_tuple']),p['presentation_hash']))
        counts['VALID_PRODUCTS_BEYOND_CAP']=max(0,len(ordered)-25)
        for p in ordered:p['paths']=[p['paths'][k] for k in sorted(p['paths'])]
        return ordered[:25],None if ordered else 'NO_VALID_GENERATED_PRODUCT',attempts,truncated,dict(counts)
    STATE['stage']='generate_cases_before_label_join';case_total=0
    with (DATA/'candidates.jsonl').open('x',encoding='utf-8',buffering=1) as out:
        for pair_index,(a,b) in enumerate(pairs):
            for direction,(anchor,target) in enumerate(((int(a),int(b)),(int(b),int(a)))):
                guard();products,abstention,attempts,truncated,counts=generate(anchor,target)
                case={'case_id':2*pair_index+direction,'pair_index':pair_index,'anchor_global_id':anchor,'target_global_id':target,
                      'component':component[target],'new_split':fold[component[target]],'anchor_smiles':parents[anchor]['parent'],
                      'products':products,'abstention':abstention,'attempts':attempts,'truncated':truncated,'counts':counts}
                out.write(json.dumps(case,separators=(',',':'),allow_nan=False)+'\n');case_total+=1;STATE['cases_completed']=case_total
            if pair_index%100==0:save(HERE/'PROGRESS.json',{**STATE,'cpu_seconds':time.process_time()-CPU0})
    cache_out.close();assert case_total==3916
    candidate_freeze={'status':'COMPLETE_CANDIDATES_BEFORE_LABEL_JOIN','candidates_sha256':sha(DATA/'candidates.jsonl'),
                      'metric_cache_sha256':sha(DATA/'metric_cache.jsonl'),'fit_rules_sha256':sha(DATA/'fit_rules.json'),
                      'partition_sha256':sha(DATA/'partition.json'),'cases':3916,'target_labels_joined':False,
                      'code_sha256':freeze['code_sha256'],'protocol_sha256':freeze['protocol_sha256']}
    save(HERE/'CANDIDATES_FREEZE.json',candidate_freeze)
    STATE['stage']='train_internal_label_join_after_candidates_freeze';tallies={s:collections.Counter() for s in ('fit','validation')}
    eligible={s:set() for s in tallies};covered={s:set() for s in tallies};eligible_components={s:set() for s in tallies}
    outs={s:(DATA/('labels_'+s+'.jsonl')).open('x',encoding='utf-8') for s in tallies}
    for case in objects(DATA/'candidates.jsonl'):
        guard();s=case['new_split'];target=case['target_global_id'];truth=parents[target]['key']
        positive=[i for i,p in enumerate(case['products']) if p['metric_key']==truth]
        wrong=len(case['products'])-len(positive);good=bool(positive) and wrong>=4
        tallies[s]['cases']+=1;tallies[s]['cases_target_present']+=bool(positive);tallies[s]['cases_eligible']+=good
        tallies[s]['products']+=len(case['products']);tallies[s]['truncated_cases']+=case['truncated']
        tallies[s]['zero_product_cases']+=not case['products']
        if positive:covered[s].add(target)
        if good:eligible[s].add(target);eligible_components[s].add(case['component'])
        outs[s].write(json.dumps({'case_id':case['case_id'],'target_global_id':target,'target_key':truth,
                                 'positive_product_indices':positive,'eligible':good},separators=(',',':'))+'\n')
    for f in outs.values():f.close()
    assert sha(DATA/'candidates.jsonl')==candidate_freeze['candidates_sha256']
    gate=len(eligible['fit'])>=300 and len(eligible['validation'])>=100 and len(eligible_components['validation'])>=20
    for name,p in sources.items():assert sha(p)==pins[name]
    assert sha(__file__)==freeze['code_sha256'] and sha(HERE/'PROTOCOL.txt')==freeze['protocol_sha256'];guard()
    files={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in DATA.iterdir() if p.is_file()}
    result={'status':'COMPLETE_FEASIBILITY_PASS' if gate else 'COMPLETE_DATA_INSUFFICIENT','gate_pass':gate,
            'original_train_pairs':1958,'fit_pairs':len(fit_pair_ids),'validation_pairs':1958-len(fit_pair_ids),
            'fit_directed_rules':len(rules),'fit_certificates_checked':checked,'cases':3916,
            'by_split':{s:{**dict(tallies[s]),'covered_target_identities':len(covered[s]),'eligible_target_identities':len(eligible[s]),
                           'eligible_components':len(eligible_components[s])} for s in tallies},
            'cache':dict(cache_count),'labels_joined_after_candidate_freeze':True,'all_paths_preserved':True,
            'fit_only_vocabulary':True,'tg01_186_queries_or_results_used':False,'cpu_seconds':time.process_time()-CPU0,
            'root_export_and_allowance':PRIOR,'measured_plus_root_allowance_seconds':PRIOR+time.process_time()-CPU0,
            'audit_reserved':150,'margin_reserved':10,'memory':limits.memory(),'wall_seconds':time.monotonic()-WALL0,
            'files':files,'freeze_sha256':sha(HERE/'FREEZE.json'),'candidate_freeze_sha256':sha(HERE/'CANDIDATES_FREEZE.json'),
            'gpu_used':False,'cloud_usd':0}
    save(HERE/'SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        result={**STATE,'status':'TECH_INCOMPLETE_UNKNOWN_NO_FIT','error_type':type(e).__name__,
                'cpu_seconds':time.process_time()-CPU0,'root_export_and_allowance':PRIOR,
                'measured_plus_root_allowance_seconds':PRIOR+time.process_time()-CPU0,'partial_caches_preserved':True,
                'tg01_186_queries_or_results_used':False,'gpu_used':False}
        save(HERE/'SUMMARY.json',result);print(json.dumps(result),flush=True);raise
