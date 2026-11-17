"""TS03 curation and pair census. No training, scores, or protected reserves."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import argparse,collections,ctypes,hashlib,importlib.util,itertools,json,sys
from pathlib import Path
import numpy as np
from rdkit import Chem,rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
FS=ROOT/'experiments/fragment_subgraph_signal_20261117'
TS1=ROOT/'experiments/structural_transform_pairs_20261117'
TS2=ROOT/'experiments/structural_transform_expanded_20261117'
WORKER_CPU_CAP=1640.0
META=ROOT/'experiments/allowed_roster_metadata_20261117/data/roster_metadata.jsonl'
METASHA='e64ab37afac02890d9ea6fae3b9ee6d38c9f9d8a8e59c293917f5deeeee6bc4e'
HELPERSHA='1e0382afba554c23d35771205ae1c35976617ceee32c9d2ab639e3013d883681'
BASESHA='a8924f0c313654b6e35c410738bc02007fead25d5b5a27cd5d1a1df561d7a71a'
STATE={'stage':'initializing','raw_completed':0,'chemical_unknown':0,'parent_unknown':0}
sys.path.insert(0,str(ROOT/'tools'));import metric_key as metric
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
spec=importlib.util.spec_from_file_location('ts01_frozen',TS1/'census.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

def guard():
    if time.process_time()-CPU0>=WORKER_CPU_CAP:raise TimeoutError('TS03 phase CPU budget; retain caches')
base.guard=guard

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)

def jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():yield json.loads(line)

def progress():
    value={**STATE,'cpu_seconds':time.process_time()-CPU0}
    save(HERE/'PROGRESS.json',value);print(json.dumps(value),flush=True)

def structures(smiles,cached):
    old=cached.get(smiles,{})
    if all(old.get(k) is not None for k in ('key','raw','scaffold')):return dict(old),True
    try:
        key=old.get('key') or metric.metric_key(smiles);raw=old.get('raw') or metric.plain_key(smiles)
        if key is None or raw is None:return {'status':'UNKNOWN'},False
        scaffold=old.get('scaffold')
        if scaffold is None:
            mol=Chem.MolFromSmiles(smiles);Chem.RemoveStereochemistry(mol);mol=metric._canon().Canonicalize(mol)
            scaffold=Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol),canonical=True,isomericSmiles=False)
        return {'key':key,'raw':raw,'scaffold':scaffold,'status':'COMPLETE'},False
    except Exception as e:return {'status':'UNKNOWN','error_type':type(e).__name__},False

def acquisition_and_duplicates(spectra):
    acquisitions=set();duplicates=set();counts=collections.Counter()
    for s in spectra:
        guard()
        adduct=str(s.get('adduct') or '')
        if not s.get('usable') or not adduct:counts['unusable_or_empty_adduct']+=1;continue
        mz=np.asarray(s['mzs'],dtype='<f8');ints=np.asarray(s['intensities'],dtype='<f8')
        assert mz.shape==ints.shape and mz.ndim==1 and len(mz) and np.isfinite(mz).all() and np.isfinite(ints).all()
        assert (mz>0).all() and (ints>=0).all() and float(ints.sum())>0
        order=np.lexsort((ints,mz));pair=np.column_stack((mz[order],ints[order])).astype('<f8')
        duplicates.add('exact:'+hashlib.sha256(pair.tobytes()).hexdigest())
        pair[:,1]/=pair[:,1].sum();duplicates.add('l1:'+hashlib.sha256(pair.tobytes()).hexdigest())
        instrument=str(s.get('instrument_type') or '').strip().casefold()
        units=str(s.get('collision_energy_orig_units') or '').strip().casefold()
        ce=s.get('collision_energy_ev') or []
        if not instrument or units!='ev' or not ce or any(v is None or not np.isfinite(v) or v<0 for v in ce):
            counts['acquisition_metadata_not_eligible']+=1;continue
        acquisitions.add(json.dumps([instrument,adduct,sorted(float(v) for v in ce),'ev'],separators=(',',':')))
        counts['eligible_acquisition_views']+=1
    return sorted(acquisitions),sorted(duplicates),dict(counts)


def main():
    global WORKER_CPU_CAP
    parser=argparse.ArgumentParser();parser.add_argument('--spectra-receipt',required=True);args=parser.parse_args()
    assert rdBase.rdkitVersion=='2026.03.3'
    controls=limits.resource_limits()
    if controls['original_mask']&4:
        k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p
        k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        assert k.SetProcessAffinityMask(k.GetCurrentProcess(),4);controls['logical_cpu']=2
    assert not (HERE/'FREEZE.json').exists(),'Preserve previous attempt/budget'
    DATA.mkdir(exist_ok=True)
    receipt_path=(ROOT/args.spectra_receipt).resolve();receipt=json.loads(receipt_path.read_text(encoding='utf-8-sig'))
    assert receipt['status']=='COMPLETE_OTHER_ADDUCT_EXPORT'
    spectra_path=ROOT/'experiments/allowed_roster_metadata_20261117/data/other_adduct_spectra.jsonl'
    hplus_receipt_path=ROOT/'experiments/allowed_roster_metadata_20261117/HPLUS_EXPORT_SUMMARY.json'
    hplus_receipt=json.loads(hplus_receipt_path.read_text(encoding='utf-8-sig'))
    hplus_path=ROOT/'experiments/allowed_roster_metadata_20261117/data/hplus_spectra.jsonl'
    assert hplus_receipt['status']=='COMPLETE_HPLUS_EXPORT' and hplus_receipt['rows']==24000
    assert sha(hplus_path)==hplus_receipt['output_sha256']
    external_cpu=receipt['new_export_cpu_seconds']
    assert receipt['rows']==61154 and 0<=external_cpu<=300
    WORKER_CPU_CAP=1800-external_cpu-150-10
    assert sha(spectra_path)==receipt['output_sha256'] and sha(META)==METASHA
    assert sha(ROOT/'tools/metric_key.py')==HELPERSHA and sha(TS1/'census.py')==BASESHA
    fsmanifest=json.loads((FS/'data/curation_manifest.json').read_text(encoding='utf-8'))
    fsfreeze_path=FS/fsmanifest['state_directory']/'CURATION_FREEZE.json'
    assert sha(fsfreeze_path)==fsmanifest['freeze_sha256']
    fsfreeze=json.loads(fsfreeze_path.read_text(encoding='utf-8'))
    source_files={'metadata':META,'spectra':spectra_path,'spectra_receipt':receipt_path,
                  'fs_manifest':FS/'data/curation_manifest.json','ts01_summary':TS1/'SUMMARY.json',
                  'fs_curation_freeze':fsfreeze_path,'ts01_freeze':TS1/'FREEZE.json',
                  'ts01_parents':TS1/'data/parents.jsonl',
                  'hplus_spectra':hplus_path,'hplus_receipt':hplus_receipt_path,
                  'ts02_summary':TS2/'SUMMARY.json','ts02_freeze':TS2/'FREEZE.json',
                  'ts02_chemistry':TS2/'data/chemical_cache.jsonl','ts02_parents':TS2/'data/parents.jsonl'}
    for name in ('curated_train.jsonl','dev_truth.json','dev_queries.jsonl'):
        p=FS/'data'/name;assert sha(p)==fsmanifest['artifacts'][name]['sha256'];source_files[name]=p
    for attempt in ('attempt02','attempt03'):
        source_files[attempt+'_chemistry']=FS/'data'/attempt/'chemical_cache.jsonl'
    ts1summary=json.loads(source_files['ts01_summary'].read_text(encoding='utf-8'))
    assert sha(source_files['ts01_freeze'])==ts1summary['freeze_sha256']
    ts1freeze=json.loads(source_files['ts01_freeze'].read_text(encoding='utf-8'))
    assert ts1freeze['code_sha256']==BASESHA and sha(TS1/'PROTOCOL.txt')==ts1freeze['protocol_sha256']
    assert sha(source_files['ts01_parents'])==ts1summary['outputs']['parents.jsonl']
    assert sha(source_files['attempt02_chemistry'])==fsfreeze['resume_cache_sha256']
    ts2summary=json.loads(source_files['ts02_summary'].read_text(encoding='utf-8'))
    assert ts2summary['status']=='COMPLETE_DATA_INSUFFICIENT' and not ts2summary['chemical_unknown'] and not ts2summary['parent_unknown']
    assert sha(source_files['ts02_freeze'])==ts2summary['freeze_sha256']
    ts2freeze=json.loads(source_files['ts02_freeze'].read_text(encoding='utf-8'))
    assert sha(TS2/'run.py')==ts2freeze['code_sha256'] and sha(TS2/'PROTOCOL.txt')==ts2freeze['protocol_sha256']
    for field,name in [('ts02_chemistry','chemical_cache.jsonl'),('ts02_parents','parents.jsonl')]:
        assert sha(source_files[field])==ts2summary['outputs'][name]
    pins={name:sha(p) for name,p in source_files.items()}
    freeze={'before_new_chemistry':True,'source_hashes':pins,'code_sha256':sha(__file__),
            'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'metric_helper_sha256':HELPERSHA,'ts01_code_sha256':BASESHA,
            'controls':controls,'worker_cpu_guard':WORKER_CPU_CAP,'new_external_export_cpu_seconds':external_cpu,
            'historical_hplus_export_cpu_seconds':hplus_receipt['total_pipeline_cpu_seconds'],
            'audit_cpu_reserved':150,'unmeasured_margin_reserved':10,'phase_cpu_cap':1800,'tag':'TS03','rdkit':rdBase.rdkitVersion,
            'development301_read_for_exclusion_only':True,'evaluation_or_scores':False,'gpu_used':False}
    save(HERE/'FREEZE.json',freeze)
    meta_by_raw=collections.defaultdict(list);all_rows={};metadata_adduct_counts=collections.Counter()
    for row in jsonl(META):
        guard()
        assert row['row'] not in all_rows
        all_rows[row['row']]=row;meta_by_raw[row['normalized_smiles']].append(row);metadata_adduct_counts[row['adduct']]+=1
    assert len(all_rows)==85154 and metadata_adduct_counts['[M+H]+']==24000
    raw_text_count=len(meta_by_raw)
    truth=json.loads(source_files['dev_truth.json'].read_text(encoding='utf-8'))
    assert len(truth)==301
    forbidden_keys={r['key'] for r in truth.values()};forbidden_scaffolds={r['scaffold'] for r in truth.values()}
    forbidden_raw=set();cached={}
    for attempt in ('attempt02','attempt03'):
        for r in jsonl(source_files[attempt+'_chemistry']):
            guard()
            if r.get('pool_only'):continue
            if r.get('key') in forbidden_keys and r.get('raw'):forbidden_raw.add(r['raw'])
            if r['smiles'] in meta_by_raw:
                cached.setdefault(r['smiles'],{}).update({k:r[k] for k in ('key','raw','scaffold') if k in r})
    for r in jsonl(source_files['ts02_chemistry']):
        assert r.get('status')!='UNKNOWN' and all(r.get(k) is not None for k in ('key','raw','scaffold'))
        if r['smiles'] in meta_by_raw:cached[r['smiles']]={k:r[k] for k in ('key','raw','scaffold')}
    forbidden_tokens=forbidden_keys|forbidden_raw
    # Dev spectra are hashed for exclusion only; no similarities or labels are fitted.
    dev_duplicates=set()
    for r in jsonl(source_files['dev_queries.jsonl']):
        _,dup,_=acquisition_and_duplicates(r['spectra']);dev_duplicates.update(dup)
    del truth
    counts=collections.Counter();by_key={};raw_to_key={};STATE['stage']='identity_scaffold_exclusions'
    ordered=sorted(meta_by_raw,key=lambda s:hashlib.sha256(('TS03|raw|'+s).encode()).digest())
    with (DATA/'chemical_cache.jsonl').open('x',encoding='utf-8',buffering=1) as out:
        for raw in ordered:
            guard();chem,reused=structures(raw,cached);counts['chemical_cache_reused']+=reused
            if chem.get('status')=='UNKNOWN':STATE['chemical_unknown']+=1
            else:
                key=chem['key']
                denied=(key in forbidden_tokens or chem['raw'] in forbidden_tokens or chem['scaffold'] in forbidden_scaffolds)
                counts['raw_excluded_dev_identity_alias_or_murcko']+=denied
                if not denied:
                    raw_to_key[raw]=key
                    node=by_key.setdefault(key,{'key':key,'raws':[],'scaffold':chem['scaffold'],'spectrum_rows':[],
                                                'acquisitions':set(),'duplicate_hashes':set(),'denied_spectrum':False})
                    assert node['scaffold']==chem['scaffold'],'Metric alias scaffold disagreement'
                    node['raws'].append(raw)
            out.write(json.dumps({'smiles':raw,**chem},separators=(',',':'))+'\n')
            STATE['raw_completed']+=1
            if STATE['raw_completed']%500==0:progress()
    counts['identities_after_structure_exclusions']=len(by_key)
    for node in by_key.values():node['smiles']=min(node['raws'],key=lambda s:hashlib.sha256(('TS03|representative|'+s).encode()).digest())
    STATE['stage']='spectral_duplicates_and_acquisitions';seen_rows=set();views_by_adduct=collections.Counter();eligible_by_adduct=collections.Counter()
    for r in itertools.chain(jsonl(hplus_path),jsonl(spectra_path)):
        guard();idx=int(r['row']);assert idx in all_rows and idx not in seen_rows;seen_rows.add(idx)
        meta=all_rows[idx];key=raw_to_key.get(meta['normalized_smiles'])
        if key is None:continue
        s=r['spectrum'];assert s['adduct']==meta['adduct'] and s['adduct']
        for field in ('instrument_type','collision_energy_orig_units','precursor_mz'):
            assert s[field]==meta[field],'Metadata/export acquisition mismatch'
        assert (s.get('collision_energy_ev') or [])==(meta.get('collision_energy_ev') or [])
        if not s['usable']:counts['unusable_views']+=1;continue
        ce=s.get('collision_energy_ev') or []
        # Preserve incomplete CE as ineligible, never drop bad entries and invent a valid tuple.
        if not s.get('ce_metadata_complete',True) or any(v is None or not np.isfinite(v) or v<0 for v in ce):
            s=dict(s,collision_energy_ev=[])
        node=by_key[key];acq,dup,vc=acquisition_and_duplicates([s]);counts.update(vc)
        views_by_adduct[s['adduct']]+=1;eligible_by_adduct[s['adduct']]+=bool(acq)
        assert set(dup)=={'exact:'+r['exact_spectral_sha256'],'l1:'+r['l1_spectral_sha256']}
        node['spectrum_rows'].append(idx);node['acquisitions'].update(acq);node['duplicate_hashes'].update(dup)
        if dev_duplicates.intersection(dup):node['denied_spectrum']=True
    assert seen_rows==set(all_rows)
    nodes=[]
    for key,node in sorted(by_key.items()):
        if node['denied_spectrum']:counts['identities_excluded_dev_spectral_duplicate']+=1;continue
        if not node['spectrum_rows']:counts['identities_without_usable_views']+=1;continue
        node['spectrum_rows'].sort();node.pop('raws');node.pop('denied_spectrum');nodes.append(node)
    del meta_by_raw,all_rows,raw_to_key,cached,by_key,dev_duplicates
    old_parents={r['parent']:r for r in jsonl(source_files['ts02_parents']) if r.get('status')=='COMPLETE'}
    dsu=base.DSU(len(nodes));registries={n:{} for n in ('murcko','parent','duplicates')};cores=collections.defaultdict(dict)
    def union_value(name,value,i):dsu.union(i,registries[name].setdefault(value,i))
    STATE['stage']='parent_inventories';STATE['parents_completed']=0
    with (DATA/'parents.jsonl').open('x',encoding='utf-8',buffering=1) as out:
        for i,node in enumerate(nodes):
            guard();union_value('murcko',node['scaffold'] or 'ACYCLIC',i)
            for h in node['duplicate_hashes']:union_value('duplicates',h,i)
            try:
                parent,_=base.canonical(node['smiles'])
                if parent in old_parents:
                    item={k:old_parents[parent][k] for k in ('parent','status','heavy_atoms','cuts_examined','decompositions')}
                    counts['parent_inventories_reused']+=1
                else:item=base.describe(node['smiles'])
            except TimeoutError:raise
            except Exception as e:item={'status':'UNKNOWN','decompositions':[],'error_type':type(e).__name__};STATE['parent_unknown']+=1
            if item.get('parent'):union_value('parent',item['parent'],i)
            node['index']=i;node['parent_status']=item['status']
            item.update(index=i,key=node['key']);out.write(json.dumps(item,separators=(',',':'))+'\n')
            for core,var in item['decompositions']:cores[core].setdefault(i,set()).add(var)
            counts['parent_status_'+item['status']]+=1;counts['decompositions']+=len(item['decompositions'])
            STATE['parents_completed']+=1
            if STATE['parents_completed']%500==0:progress()
    STATE['stage']='components_and_pairs'
    for bucket in cores.values():
        guard();indices=sorted(bucket)
        for i in indices[1:]:dsu.union(indices[0],i)
    components=collections.defaultdict(list)
    for i in range(len(nodes)):components[dsu.find(i)].append(i)
    for members in components.values():
        key=min(nodes[i]['key'] for i in members);part='heldout' if base.draw('TS03|split|'+key,5)==0 else 'train'
        for i in members:
            nodes[i]['component']=key;nodes[i]['split']=part
            nodes[i]['role']='fit' if part=='train' else ('anchor' if base.draw('TS03|role|'+nodes[i]['key'],2)==0 else 'query')
    positive=set();compatible=set();train_cores=set();iterations=0
    pair_adducts=collections.defaultdict(set)
    for core,bucket in cores.items():
        guard()
        for i,j in itertools.combinations(sorted(bucket),2):
            iterations+=1
            if iterations%1000==0:guard()
            if not any(a!=b for a in bucket[i] for b in bucket[j]):continue
            assert nodes[i]['component']==nodes[j]['component'] and nodes[i]['split']==nodes[j]['split']
            positive.add((i,j))
            if len(positive)>=500000:raise MemoryError('Pair ceiling reached; remaining labels UNKNOWN')
            if nodes[i]['acquisitions']&nodes[j]['acquisitions']:
                compatible.add((i,j))
                pair_adducts[(i,j)].update(json.loads(a)[1] for a in nodes[i]['acquisitions']&nodes[j]['acquisitions'])
                if nodes[i]['split']=='train':train_cores.add(core)
    anchors=[i for i,n in enumerate(nodes) if n['role']=='anchor' and n['parent_status']=='COMPLETE']
    queries=[i for i,n in enumerate(nodes) if n['role']=='query' and n['parent_status']=='COMPLETE']
    opportunities=[];eligible_components=set();STATE['stage']='heldout_opportunities'
    for i in queries:
        guard();pos=[];neg=[]
        for j in anchors:
            if not nodes[i]['acquisitions']&nodes[j]['acquisitions']:continue
            pair=(min(i,j),max(i,j));(pos if pair in positive else neg).append(j)
        eligible=bool(pos) and len(neg)>=25
        if eligible:eligible_components.add(nodes[i]['component'])
        opportunities.append({'index':i,'component':nodes[i]['component'],'positive_anchors':len(pos),
                              'negative_anchors':len(neg),'eligible':eligible})
    ntrain=sum(nodes[i]['split']=='train' for i,j in compatible);neligible=sum(r['eligible'] for r in opportunities)
    adduct_details={a:{'source_views':int(metadata_adduct_counts[a]),'usable_views_before_duplicate_exclusion':int(views_by_adduct[a]),
                      'eligible_views_before_duplicate_exclusion':int(eligible_by_adduct[a]),
                      'compatible_pairs':0,'train_positive_pairs':0,'heldout_positive_pairs':0} for a in sorted(metadata_adduct_counts)}
    for (i,j),adducts in pair_adducts.items():
        for a in adducts:
            adduct_details[a]['compatible_pairs']+=1
            adduct_details[a]['train_positive_pairs' if nodes[i]['split']=='train' else 'heldout_positive_pairs']+=1
    passed=(not STATE['chemical_unknown'] and not STATE['parent_unknown'] and ntrain>=300 and len(train_cores)>=50
            and neligible>=100 and len(eligible_components)>=20)
    guard()
    with (DATA/'identities.jsonl').open('x',encoding='utf-8') as out:
        for node in nodes:
            node['acquisitions']=sorted(node['acquisitions']);node['duplicate_hashes']=sorted(node['duplicate_hashes'])
            out.write(json.dumps(node,separators=(',',':'))+'\n')
    np.save(DATA/'positive_pairs.npy',np.asarray(sorted(positive),np.int32).reshape(-1,2),allow_pickle=False)
    np.save(DATA/'compatible_positive_pairs.npy',np.asarray(sorted(compatible),np.int32).reshape(-1,2),allow_pickle=False)
    save(DATA/'query_opportunities.json',opportunities)
    for name,path in source_files.items():assert sha(path)==pins[name]
    assert sha(__file__)==freeze['code_sha256'] and sha(HERE/'PROTOCOL.txt')==freeze['protocol_sha256']
    outputs={p.name:sha(p) for p in DATA.iterdir() if p.is_file()}
    measured=time.process_time()-CPU0
    result={'status':'COMPLETE_GATE_PASS' if passed else ('COMPLETE_UNKNOWN_NO_FIT' if STATE['chemical_unknown'] or STATE['parent_unknown'] else 'COMPLETE_DATA_INSUFFICIENT'),
            'raw_texts':raw_text_count,'source_spectral_rows':85154,'adduct_details':adduct_details,'retained_identities':len(nodes),
            'retained_spectral_rows':sum(len(n['spectrum_rows']) for n in nodes),'counts':dict(counts),
            'positive_pairs_structural':len(positive),'positive_pairs_acquisition_compatible':len(compatible),
            'train_positive_pairs_compatible':ntrain,'train_positive_core_port_signatures':len(train_cores),
            'heldout_positive_pairs_compatible':len(compatible)-ntrain,'components':len(components),
            'largest_component':max(map(len,components.values()),default=0),'heldout_anchor_identities':len(anchors),
            'heldout_query_identities':len(queries),'heldout_queries_with_positive_anchor':sum(r['positive_anchors']>0 for r in opportunities),
            'heldout_queries_with_25_negative_anchors':sum(r['negative_anchors']>=25 for r in opportunities),
            'eligible_heldout_queries':neligible,'eligible_heldout_components':len(eligible_components),
            'gate_pass':passed,'chemical_unknown':STATE['chemical_unknown'],'parent_unknown':STATE['parent_unknown'],
            'worker_cpu_seconds':measured,'new_external_export_cpu_seconds':external_cpu,
            'historical_hplus_export_cpu_seconds':hplus_receipt['total_pipeline_cpu_seconds'],
            'measured_phase_cpu_seconds':measured+external_cpu,'audit_cpu_reserved':150,'unmeasured_margin_reserved':10,
            'wall_seconds':time.monotonic()-WALL0,'memory':limits.memory(),'outputs':outputs,
            'freeze_sha256':sha(HERE/'FREEZE.json'),'spectra_source_sha256':pins['spectra'],
            'development301_exclusion_only':True,'scores_or_training':False,'gpu_used':False,'cloud_usd':0}
    save(HERE/'SUMMARY.json',result);STATE['stage']=result['status'];progress();print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        result={**STATE,'status':'TECH_INCOMPLETE_UNKNOWN_NO_FIT','error_type':type(error).__name__,
                'worker_cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,
                'partial_cache_preserved':True,'scores_or_training':False,'gpu_used':False,'cloud_usd':0}
        save(HERE/'SUMMARY.json',result);STATE['stage']=result['status'];progress();print(json.dumps(result),flush=True);raise
