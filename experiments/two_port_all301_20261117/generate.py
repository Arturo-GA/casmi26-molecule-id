"""TC02 four frozen grammars/controls on all301; no query truth enters generation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import collections,ctypes,hashlib,json,math,sys
from pathlib import Path
import numpy as np
from rdkit import Chem,rdBase
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
CORE=ROOT/'experiments/two_port_generator_core_20261117';TC=ROOT/'experiments/two_port_composition_20261117'
TG2=ROOT/'experiments/transform_compositional_all301_20261117';Q=ROOT/'experiments/generator_full_development_queries_20261117'
sys.path.insert(0,str(CORE));import core
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
ARMS=('TWO_COS','TWO_PRIOR','TWO_GRAPH','ONE_COS_MATCHED');PRIOR=0.;FAILED_CPU=1.84375;STATE={'stage':'initializing','records':0}

def guard():
    if PRIOR+FAILED_CPU+time.process_time()-CPU0+150+30>=3600:raise TimeoutError('TC02 phase3600CPU cap including prep/failure/eval/audit')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):guard();h.update(b)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():yield json.loads(line)
def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)

def reconstruct_candidate(grammar,c,vb):
    try:text=(core.tc.reconstruct if grammar=='TWO' else core.mass.cuts.reconstruct)(c,vb)
    except AssertionError:return None,'RECONSTRUCTION_REJECTED'
    except (ValueError,RuntimeError) as e:return None,'RECONSTRUCTION_'+type(e).__name__
    try:return core.mass.neutral_inventory(text),None
    except core.mass.OutsideDomain as e:return None,str(e)
    except (ValueError,RuntimeError) as e:return None,'RECONSTRUCTION_'+type(e).__name__

def toy_equivalence():
    c='[1*]c1ccc(F)cc1.[2*]c1ccccc1';va='[1*]O[2*]';rule=core.canonical_rule(va,'[1*]CO[2*]')
    parent=core.tc.reconstruct(c,va);expected=core.apply_rules(parent,[(c,va,2)],[rule],guard=guard)
    actual=set();pi,_=core.tc.inventory(Chem.MolFromSmiles(parent));ai,aq=core.tc.inventory(Chem.MolFromSmiles(va))
    for source,target in rule['port_orbit']:
        if source!=va:continue
        value,reason=reconstruct_candidate('TWO',c,target);assert reason is None
        product,comp,mass=value;bi,bq=core.tc.inventory(Chem.MolFromSmiles(target))
        assert aq==bq and core.tc.delta(ai,bi)==core.tc.delta(pi,comp)
        actual.add(core.metric.metric_key(product))
    assert actual=={p['metric_key'] for p in expected['products']} and len(actual)==2
    duplicate_core='[1*]C([2*])(c1ccccc1)c1ccccc1'
    valid,reason=reconstruct_candidate('TWO',duplicate_core,'[1*]CC[2*]');assert valid is not None and reason is None
    invalid,reason=reconstruct_candidate('TWO',duplicate_core,'[1*]C[2*]');assert invalid is None and reason=='RECONSTRUCTION_REJECTED'
    rejected=core.apply_rules(valid[0],[(duplicate_core,'[1*]CC[2*]',1)],
                             [core.canonical_rule('[1*]CC[2*]','[1*]C[2*]')],guard=guard)
    assert not rejected['products'] and rejected['attempts']==1 and rejected['counts']['RECONSTRUCTION_REJECTED']==1
    assert core.mass.cuts.reconstruct('[1*]CCCCCCCCCC','[1*]N')==core.tc.text(Chem.MolFromSmiles('CCCCCCCCCCN'))
    return {'optimized_recipe_matches_pinned_core_two_orientation_toy':True,'one_port_exact_toy':True,'parallel_bond_rejection_not_fatal':True}

def main():
    global PRIOR
    assert rdBase.rdkitVersion=='2026.03.3';controls=limits.resource_limits()
    if controls['original_mask']&4:
        k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        assert k.SetProcessAffinityMask(k.GetCurrentProcess(),4);controls['logical_cpu']=2
    assert not (HERE/'GENERATION_FREEZE.json').exists(),'Preserve attempts and cumulative CPU'
    failed=read(HERE/'attempt01/GENERATION_SUMMARY.json');oldfreeze=read(HERE/'attempt01/GENERATION_FREEZE.json')
    assert failed['status']=='INCOMPLETE_UNKNOWN_NO_EVALUATION' and failed['records']==9
    assert failed['cpu_seconds_this_worker']==FAILED_CPU and sha(HERE/'attempt01/generate.py')==oldfreeze['code_sha256']
    ps=read(HERE/'PREPARATION_SUMMARY.json');pm=read(DATA/'preparation_manifest.json');pf=read(HERE/'PREPARATION_FREEZE.json')
    assert ps['status']==pm['status']=='READY_SELECTED_REFERENCE_INVENTORIES_MATCHED_FIT_NO_PRODUCTS'
    assert sha(DATA/'preparation_manifest.json')==ps['manifest_sha256'];assert sha(HERE/'PREPARATION_FREEZE.json')==pm['preparation_freeze_sha256']
    PRIOR=ps['cpu_seconds_this_worker'];assert PRIOR<=1200
    assert sha(HERE/'prepare.py')==pf['code_sha256'] and sha(HERE/'PROTOCOL.txt')==pf['protocol_sha256']
    for name,e in pm['files'].items():assert sha(DATA/name)==e['sha256']
    assert sha(CORE/'core.py')==pm['core_sha256'] and sha(ROOT/'tools/metric_key.py')==pm['helper_sha256']
    oldseal=read(TG2/'PRODUCTS_FREEZE.json');qr=read(Q/'SUMMARY.json')
    assert oldseal['status']=='COMPLETE_PRODUCTS_NO_QUERY_TRUTH' and qr['status']=='COMPLETE_ALL301_QUERY_VIEWS_NO_TRUTH'
    sources={'failed_attempt_summary':HERE/'attempt01/GENERATION_SUMMARY.json','failed_attempt_prefix':HERE/'attempt01/data/products.jsonl',
             'technical_amendment':HERE/'TECHNICAL_AMENDMENT_01.txt',
             'preparation_summary':HERE/'PREPARATION_SUMMARY.json','preparation_manifest':DATA/'preparation_manifest.json',
             'reference_inventories':DATA/'reference_inventories.jsonl','oriented_rules':DATA/'oriented_rules.json',
             'matched_one_port_rules':DATA/'matched_one_port_rules.json','tg02_products_freeze':TG2/'PRODUCTS_FREEZE.json',
             'ranked_anchors':TG2/'data/ranked_anchors.jsonl','reference_metadata':TG2/'data/reference_metadata.npz',
             'reference_manifest':TG2/'data/reference_manifest.json','query_export_summary':Q/'SUMMARY.json',
             'query_ids':Q/'data/query_ids.json','query_metadata':Q/'data/query_metadata.npz','query_spectra':Q/'data/query_spectra.npz',
             'tc01_summary':TC/'SUMMARY.json','tc01_partition':TC/'data/partition.json','tc01_fit_rules':TC/'data/fit_rules.jsonl'}
    for name in ('query_ids','query_metadata','query_spectra'):assert sha(sources[name])==qr['files'][sources[name].name]['sha256']
    assert sha(sources['query_export_summary'])==oldseal['query_export_summary_sha256']
    assert sha(sources['ranked_anchors'])==oldseal['files']['ranked_anchors.jsonl']['sha256']
    assert sha(sources['reference_manifest'])==oldseal['reference_manifest_sha256']
    assert sha(sources['reference_metadata'])==read(sources['reference_manifest'])['files']['reference_metadata.npz']['sha256']
    for name in ('tc01_summary','tc01_partition','tc01_fit_rules','tg02_products_freeze'):
        assert sha(sources[name])==pm['source_hashes'][name]
    pins={n:sha(p) for n,p in sources.items()}
    freeze={'source_hashes':pins,'code_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),
            'core_sha256':pm['core_sha256'],'helper_sha256':pm['helper_sha256'],'arms':list(ARMS),'queries':301,
            'prior_new_phase_cpu_seconds':PRIOR,'failed_attempt_cpu_seconds':FAILED_CPU,'phase_cpu_cap':3600,'before_new_products':True,'controls':controls,
            'attempt_number':2,'previous_attempt_directory':'attempt01','query_truth_or_failure_lists_read':False,'gpu_used':False}
    save(HERE/'GENERATION_FREEZE.json',freeze);core.tc.guard=guard;core.mass.cuts.guard=guard
    save(HERE/'CURRENT_ATTEMPT.json',{'attempt':2,'authority':'GENERATION_FREEZE.json','prior_preserved_in':'attempt01','status':'RUNNING_NO_EVALUATION'})
    save(HERE/'GENERATION_TOYS.json',toy_equivalence())
    refs={r['index']:r for r in rows(sources['reference_inventories'])};rules=read(sources['oriented_rules'])
    oriented={g:collections.defaultdict(list) for g in rules}
    for grammar,options in rules.items():
        for r in options:r['delta']={int(z):int(v) for z,v in r['delta'].items()};oriented[grammar][r['Va']].append(r)
    ranked={r['query']:r for r in rows(sources['ranked_anchors'])};assert set(ranked)==set(range(301))
    with np.load(sources['reference_metadata'],allow_pickle=False) as z:permutation=z['structure_permutation'];mass_ok=z['mass_context_ok'];domain=z['structure_domain_ok']
    with np.load(sources['query_spectra'],allow_pickle=False) as z:qi=z['identity'];prec=z['precursor'];adduct=z['adduct_id']
    with np.load(sources['query_metadata'],allow_pickle=False) as z:qdomain=z['domain_ok']
    observations=collections.defaultdict(list);errors={}
    for i,p,a in zip(qi,prec,adduct):
        i=int(i);a=int(a)
        if a<0 or a>=len(qr['adduct_order']):errors[i]='UNKNOWN_ADDUCT';continue
        observations[i].append({'precursor_mz':float(p),'adduct':qr['adduct_order'][a]})
    contexts={}
    for q in range(301):
        if not qdomain[q]:errors.setdefault(q,'QUERY_DOMAIN_INELIGIBLE')
        if q in errors:continue
        try:contexts[q]=core.mass.mass_context(observations[q])[0]
        except core.mass.OutsideDomain as e:errors[q]=str(e)
    assert sum(len(r['cos_ids'])==25 and r['changed_count']>=13 for r in ranked.values())==71
    for r in ranked.values():assert r['mapped_ids']==[int(permutation[i]) for i in r['cos_ids']]
    metrics={};proposals={};recipes={};cache_count=collections.Counter();anchor_keys={}
    cache_out=(DATA/'metric_cache.jsonl').open('x',encoding='utf-8',buffering=1)
    recipe_out=(DATA/'recipe_cache.jsonl').open('x',encoding='utf-8',buffering=1)
    def metric(s):
        if s not in metrics:
            value=core.metric.metric_key(s);metrics[s]=value if isinstance(value,str) and core.KEY.fullmatch(value) else None
            cache_out.write(json.dumps({'smiles':s,'metric_key':metrics[s]},separators=(',',':'))+'\n')
        return metrics[s]
    def proposals_for(j,grammar):
        if (j,grammar) in proposals:return proposals[j,grammar]
        p=refs[j]
        if j not in anchor_keys:
            anchor_keys[j]=metric(p['parent']);assert anchor_keys[j] is not None and anchor_keys[j]==p['key'],'No UNKNOWN source metric identity'
        candidates={}
        for entry in p['two_port' if grammar=='TWO' else 'one_port']:
            c,va=entry[:2]
            for r in oriented[grammar].get(va,()):
                token=core.digest(c+'|'+va+'|'+r['Vb']);ident=(c,va,r['Vb'],tuple(r['canonical_rule']))
                candidates[ident]=(-r['frequency_train_pairs'],token,c,r,p['heavy_atoms']-r['source_heavy'])
        proposals[j,grammar]=sorted(candidates.values(),key=lambda v:(v[0],v[1]));return proposals[j,grammar]
    def generate(q,arm):
        if q in errors:return [],errors[q],0,False,{}
        r=ranked[q];ids=r['prior_ids'] if arm=='TWO_PRIOR' else r['cos_ids']
        priorities=r['prior_mass_priorities'] if arm=='TWO_PRIOR' else r['cos_priorities']
        if not ids:return [],'NO_COMPATIBLE_REFERENCE',0,False,{}
        grammar='ONE' if arm=='ONE_COS_MATCHED' else 'TWO';products={};counts=collections.Counter();attempts=0;truncated=False;masscache={}
        for ordinal,(i,priority) in enumerate(zip(ids,priorities)):
            guard();j=int(permutation[i]) if arm=='TWO_GRAPH' else i
            if not mass_ok[i]:counts['REFERENCE_OBSERVED_MASS_INCONSISTENT']+=1;continue
            if not domain[j]:counts['STRUCTURE_OUTSIDE_DOMAIN']+=1;continue
            p=refs[j];parentcomp={int(z):n for z,n in p['inventory'].items()}
            for _,token,c,rule,nc in proposals_for(j,grammar):
                guard()
                if attempts>=4096:truncated=True;break
                attempts+=1
                if nc<10 or nc*10<7*(nc+rule['target_heavy']):counts['PRODUCT_CORE_FRACTION_OUTSIDE_SCOPE']+=1;continue
                composition=dict(parentcomp)
                for z,v in rule['delta'].items():composition[z]=composition.get(z,0)+v
                composition={z:n for z,n in composition.items() if n}
                if any(n<0 for n in composition.values()):counts['NEGATIVE_ELEMENT_COUNT']+=1;continue
                masskey=tuple(sorted(composition.items()))
                if masskey not in masscache:
                    try:masscache[masskey]=max(abs(core.mass.ion_mz(composition,a)-mz)/tol for a,mz,tol in contexts[q])
                    except core.mass.OutsideDomain:masscache[masskey]=None
                err=masscache[masskey]
                if err is None:counts['ION_COMPOSITION_OUTSIDE_DOMAIN']+=1;continue
                if err>1:counts['MASS_INCOMPATIBLE']+=1;continue
                recipe=(grammar,j,token)
                if recipe not in recipes:
                    value,reason=reconstruct_candidate(grammar,c,rule['Vb'])
                    if reason:recipes[recipe]=(None,reason)
                    else:
                        product,actual,neutralmass=value
                        assert actual==composition and core.tc.delta(parentcomp,actual)==rule['delta']
                        assert nc*10>=7*sum(n for z,n in actual.items() if z>1)
                        neutralparent=sum(core.mass.PT.GetMostCommonIsotopeMass(z)*n for z,n in parentcomp.items())
                        deltamu=sum(core.mass.PT.GetMostCommonIsotopeMass(z)*n for z,n in rule['delta'].items())
                        assert math.isclose(neutralmass-neutralparent,deltamu,rel_tol=0,abs_tol=1e-6)
                        recipes[recipe]=((product,actual,metric(product)),None)
                    value,reason=recipes[recipe]
                    recipe_out.write(json.dumps({'grammar':grammar,'structure_reference':j,'token':token,'smiles':value[0] if value else None,'reason':reason},separators=(',',':'))+'\n')
                    cache_count['new_reconstructions']+=1
                else:cache_count['reused_reconstructions']+=1
                value,reason=recipes[recipe]
                if reason:counts[reason]+=1;continue
                product,actual,key=value;assert actual==composition
                if key is None:counts['METRIC_UNKNOWN']+=1;continue
                if key==anchor_keys[j]:counts['UNCHANGED_IDENTITY']+=1;continue
                ranking=(int(priority),err,-rule['frequency_train_pairs']);presentation=core.digest(key+'|'+product)
                path={'grammar':grammar,'spectral_reference':i,'structure_reference':j,'anchor_rank':ordinal,'priority':int(priority),
                      'core':c,'Va':rule['Va'],'Vb':rule['Vb'],'canonical_rule':rule['canonical_rule'],'token':token,'product_smiles':product}
                pathkey=(i,j,token)
                if key not in products:
                    products[key]={'metric_key':key,'smiles':product,'ranking_tuple':list(ranking),'presentation_hash':presentation,
                                   'anchor_rank':ordinal,'aliases':{product},'paths':{pathkey:path}}
                else:
                    item=products[key];item['aliases'].add(product);item['paths'][pathkey]=path
                    if (ranking,presentation)<(tuple(item['ranking_tuple']),item['presentation_hash']):item.update(smiles=product,ranking_tuple=list(ranking),presentation_hash=presentation,anchor_rank=ordinal)
            if truncated:break
        ordered=sorted(products.values(),key=lambda p:(tuple(p['ranking_tuple']),p['presentation_hash']));counts['VALID_PRODUCTS_BEYOND_CAP']=max(0,len(ordered)-25)
        for p in ordered:p['aliases']=sorted(p['aliases']);p['paths']=[p['paths'][k] for k in sorted(p['paths'])]
        return ordered[:25],None if ordered else 'NO_VALID_GENERATED_PRODUCT',attempts,truncated,dict(counts)
    old_prefix=sources['failed_attempt_prefix'].read_text(encoding='utf-8').splitlines();assert len(old_prefix)==9
    totals=collections.Counter();abstentions=collections.Counter();STATE['stage']='all301_four_lists_no_truth'
    with (DATA/'products.jsonl').open('x',encoding='utf-8',buffering=1) as out:
        for q in range(301):
            for arm in ARMS:
                products,reason,attempts,truncated,counts=generate(q,arm)
                line=json.dumps({'arm':arm,'query':q,'products':products,'abstention':reason,'attempts':attempts,'truncated':truncated,'counts':counts},separators=(',',':'),allow_nan=False)
                if STATE['records']<9:assert line==old_prefix[STATE['records']],'Pre-failure scientific prefix changed'
                out.write(line+'\n')
                STATE['records']+=1;totals[arm+'_products']+=len(products);totals[arm+'_truncated']+=truncated
                if reason:abstentions[arm+'|'+reason]+=1
            if (q+1)%10==0:save(HERE/'GENERATION_PROGRESS.json',{**STATE,'queries_completed':q+1,'cpu_seconds_this_worker':time.process_time()-CPU0})
    cache_out.close();recipe_out.close();assert STATE['records']==1204
    np.save(DATA/'query_indices.npy',np.arange(301,dtype=np.int32),allow_pickle=False)
    for n,p in sources.items():assert sha(p)==pins[n]
    assert sha(__file__)==freeze['code_sha256'] and sha(HERE/'PROTOCOL.txt')==freeze['protocol_sha256'];guard()
    files={n:{'sha256':sha(DATA/n),'bytes':(DATA/n).stat().st_size} for n in ('products.jsonl','metric_cache.jsonl','query_indices.npy')}
    elapsed=time.process_time()-CPU0
    seal={'status':'COMPLETE_PRODUCTS_NO_QUERY_TRUTH','queries':301,'records':1204,'arms':list(ARMS),'files':files,
          'core_sha256':pm['core_sha256'],'helper_sha256':pm['helper_sha256'],'code_sha256':freeze['code_sha256'],
          'protocol_sha256':freeze['protocol_sha256'],'phase2_freeze_sha256':sha(HERE/'GENERATION_FREEZE.json'),
          'preparation_summary_sha256':pins['preparation_summary'],'preparation_manifest_sha256':pins['preparation_manifest'],
          'graph_effectiveness':oldseal['graph_effectiveness'],'cos_scores_freeze_sha256':oldseal['cos_scores_freeze_sha256'],
          'failed_attempt_cpu_seconds':FAILED_CPU,'failed_attempt_summary_sha256':pins['failed_attempt_summary'],
          'technical_amendment_sha256':pins['technical_amendment'],
          'previous_generation_attempts':[{'summary_relpath':'attempt01/GENERATION_SUMMARY.json','sha256':pins['failed_attempt_summary'],'cpu_seconds_this_worker':FAILED_CPU}],
          'measured_phase_cpu_seconds':PRIOR+FAILED_CPU+elapsed,'query_structures_or_truth_read':False}
    for n in ('query_export_summary','query_ids','query_metadata','tg02_products_freeze','ranked_anchors','tc01_summary','tc01_partition','tc01_fit_rules','matched_one_port_rules'):seal[n+'_sha256']=pins[n]
    save(HERE/'PRODUCTS_FREEZE.json',seal)
    result={'status':seal['status'],'queries':301,'records':1204,'totals':dict(totals),'abstentions':dict(abstentions),'cache':dict(cache_count),
            'cpu_seconds_this_worker':elapsed,'prior_preparation_cpu_seconds':PRIOR,'failed_attempt_cpu_seconds':FAILED_CPU,'measured_phase_cpu_seconds':PRIOR+FAILED_CPU+elapsed,
            'failed_prefix_records_reproduced_identically':9,'historical_tc01_and_tg02_cpu_separate_not_recharged':True,'wall_seconds':time.monotonic()-WALL0,'memory':limits.memory(),
            'products_freeze_sha256':sha(HERE/'PRODUCTS_FREEZE.json'),'query_structures_or_truth_read':False,'gpu_used':False,'new_downloads':0}
    save(HERE/'GENERATION_SUMMARY.json',result)
    save(HERE/'CURRENT_ATTEMPT.json',{'attempt':2,'authority':'PRODUCTS_FREEZE.json','prior_preserved_in':'attempt01','status':'COMPLETE'})
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        save(HERE/'GENERATION_SUMMARY.json',{**STATE,'status':'INCOMPLETE_UNKNOWN_NO_EVALUATION','error_type':type(e).__name__,
              'cpu_seconds_this_worker':time.process_time()-CPU0,'prior_preparation_cpu_seconds':PRIOR,'partial_caches_preserved':True,
              'failed_attempt_cpu_seconds':FAILED_CPU,'query_structures_or_truth_read':False,'gpu_used':False});raise
