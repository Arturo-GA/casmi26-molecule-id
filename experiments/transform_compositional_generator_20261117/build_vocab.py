"""TG01: certified TRAIN terminal replacements and toy validation only."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import time
CPU0=time.process_time();WALL0=time.monotonic()
import collections,ctypes,hashlib,itertools,json,re,sys
from pathlib import Path
import numpy as np
from rdkit import rdBase
import generator

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=HERE/'data'
TS3=ROOT/'experiments/structural_transform_multiadduct_20261117';BUNDLE=TS3/'data/bundle'
MANIFEST_SHA='29c8269685e7877077e4e8c5800a6256d2e0091ca5e97d24651fff28ad165cfd'
HELPER_SHA='1e0382afba554c23d35771205ae1c35976617ceee32c9d2ab639e3013d883681'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'));import check_membership as limits
STATE={'stage':'initializing','train_parent_rows_decoded':0,'train_pairs_completed':0,'certificates':0}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()

def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)

def guard():
    if time.process_time()-CPU0>=530:raise TimeoutError('TG01 budget with60audit+10margin')

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def main():
    assert rdBase.rdkitVersion=='2026.03.3';controls=limits.resource_limits()
    if controls['original_mask']&4:
        k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p
        k.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        assert k.SetProcessAffinityMask(k.GetCurrentProcess(),4);controls['logical_cpu']=2
    assert not (HERE/'FREEZE.json').exists(),'Preserve attempt and budget'
    DATA.mkdir(exist_ok=True)
    assert sha(BUNDLE/'bundle_manifest.json')==MANIFEST_SHA
    manifest=read(BUNDLE/'bundle_manifest.json');summary=read(TS3/'SUMMARY.json')
    assert manifest['source_gate_summary_sha256']==sha(TS3/'SUMMARY.json') and summary['gate_pass']
    assert sha(TS3/'ALL_VIEW_DUPLICATE_CHECK.json')==manifest['all_view_duplicate_check_sha256']
    assert read(TS3/'ALL_VIEW_DUPLICATE_CHECK.json')['status']=='PASS_UNCHANGED_POPULATION_AND_PARTITION'
    sources={'train_labels':BUNDLE/'train_labels.npz','identity_metadata':BUNDLE/'identity_metadata.npz',
             'parent_cache':TS3/'data/parents.jsonl','census_summary':TS3/'SUMMARY.json',
             'bundle_manifest':BUNDLE/'bundle_manifest.json'}
    for name in ('train_labels','identity_metadata'):assert sha(sources[name])==manifest['files'][name+'.npz']['sha256']
    assert sha(sources['parent_cache'])==summary['outputs']['parents.jsonl']
    assert sha(ROOT/'tools/metric_key.py')==HELPER_SHA
    pins={k:sha(v) for k,v in sources.items()}
    freeze={'source_hashes':pins,'before_train_values':True,'code_sha256':sha(__file__),
            'generator_sha256':sha(HERE/'generator.py'),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),
            'metric_helper_sha256':HELPER_SHA,'ts01_operator_sha256':generator.BASE_SHA,
            'rdkit':rdBase.rdkitVersion,'controls':controls,'cpu_cap_seconds':600,
            'worker_guard_seconds':530,'audit_reserved_seconds':60,'margin_seconds':10,
            'heldout_labels_or_structures_decoded':False,'gpu_used':False}
    save(HERE/'FREEZE.json',freeze)
    generator.cuts.guard=guard
    toy=generator.synthetic_checks();generator.cuts.guard=guard
    save(HERE/'SYNTHETIC_CHECKS.json',{'status':'PASS','checks':toy,'generator_sha256':freeze['generator_sha256']})
    with np.load(sources['train_labels'],allow_pickle=False) as z:pairs=z['positive_pairs'];core_offsets=z['core_offsets'];core_ids=z['core_ids']
    with np.load(sources['identity_metadata'],allow_pickle=False) as z:split=z['split'];component=z['component']
    assert len(pairs)==summary['train_positive_pairs_compatible']==1958
    assert (pairs[:,0]<pairs[:,1]).all() and len({tuple(p) for p in pairs})==len(pairs)
    assert (split[pairs]==0).all() and (component[pairs[:,0]]==component[pairs[:,1]]).all()
    desired={int(i) for i in pairs.ravel()};parents={};seen_indices=set()
    suffix=re.compile(rb',"index":([0-9]+),"key":"[A-Z]{14}"}\s*$')
    STATE['stage']='decode_train_endpoints_only'
    with sources['parent_cache'].open('rb') as f:
        for raw in f:
            guard();match=suffix.search(raw)
            assert match is not None,'Frozen parent-cache suffix schema changed'
            index=int(match.group(1));assert index not in seen_indices;seen_indices.add(index)
            if index not in desired:continue
            item=json.loads(raw);assert item['index']==index and item['status']=='COMPLETE'
            parents[index]=item;STATE['train_parent_rows_decoded']+=1
    assert set(parents)==desired and len(seen_indices)==summary['retained_identities']
    assert len({int(c) for c in core_ids})==summary['train_positive_core_port_signatures']
    rules=collections.defaultdict(lambda:{'pairs':set(),'cores':set()});core_union=set();certificate_core_counts=[]
    STATE['stage']='all_train_certified_alternatives'
    with (DATA/'certificates.jsonl').open('x',encoding='utf-8',buffering=1) as out:
        for pos,(a,b) in enumerate(pairs):
            guard();a,b=int(a),int(b);left=parents[a];right=parents[b]
            la=collections.defaultdict(set);lb=collections.defaultdict(set)
            for c,v in left['decompositions']:la[c].add(v)
            for c,v in right['decompositions']:lb[c].add(v)
            ncore=0
            for core in sorted(set(la)&set(lb)):
                alternatives=[(va,vb) for va,vb in itertools.product(sorted(la[core]),sorted(lb[core])) if va!=vb]
                if not alternatives:continue
                ncore+=1;core_union.add(core)
                for va,vb in alternatives:
                    guard()
                    assert generator.cuts.reconstruct(core,va)==left['parent']
                    assert generator.cuts.reconstruct(core,vb)==right['parent']
                    for source,target,vs,vt in ((a,b,va,vb),(b,a,vb,va)):
                        rec={'source_index':source,'target_index':target,'pair_index':pos,'core':core,
                             'source_variable':vs,'target_variable':vt}
                        out.write(json.dumps(rec,separators=(',',':'))+'\n');STATE['certificates']+=1
                        rules[(vs,vt)]['pairs'].add((source,target));rules[(vs,vt)]['cores'].add(core)
            assert ncore==int(core_offsets[pos+1]-core_offsets[pos]) and ncore>0
            certificate_core_counts.append(ncore);STATE['train_pairs_completed']+=1
    assert len(core_union)==summary['train_positive_core_port_signatures']
    records=[]
    for (source,target),support in sorted(rules.items()):
        records.append({'source_variable':source,'target_variable':target,'frequency_train_pairs':len(support['pairs']),
                        'certifying_core_count':len(support['cores']),
                        'rule_sha256':generator.digest(source+'|'+target)})
    save(DATA/'rules.json',records)
    for name,p in sources.items():assert sha(p)==pins[name]
    assert sha(__file__)==freeze['code_sha256'] and sha(HERE/'generator.py')==freeze['generator_sha256']
    assert sha(HERE/'PROTOCOL.txt')==freeze['protocol_sha256'];guard()
    outputs={p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in DATA.iterdir() if p.is_file()}
    result={'status':'READY_TRAIN_VOCAB_AND_TOYS_NO_HELDOUT_GENERATION','train_positive_pairs':len(pairs),
            'train_endpoint_identities_decoded':len(parents),'other_parent_rows_not_decoded':len(seen_indices)-len(parents),
            'certifying_core_signatures':len(core_union),'directed_certificates':STATE['certificates'],
            'directed_variable_rules':len(records),'maximum_core_alternatives_per_pair':max(certificate_core_counts),
            'total_rule_pair_support':sum(r['frequency_train_pairs'] for r in records),'toy_checks_passed':True,
            'query_structures_or_heldout_labels_decoded':False,'catalogue_used':False,'heldout_products_or_scores':False,
            'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,'memory':limits.memory(),
            'audit_cpu_reserved':60,'unmeasured_margin_reserved':10,'freeze_sha256':sha(HERE/'FREEZE.json'),
            'outputs':outputs,'gpu_used':False,'cloud_usd':0}
    save(HERE/'SUMMARY.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        result={**STATE,'status':'TECH_INCOMPLETE_NO_HELDOUT','error_type':type(e).__name__,
                'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,
                'partial_files_preserved':True,'query_structures_or_heldout_labels_decoded':False,'gpu_used':False}
        save(HERE/'SUMMARY.json',result);print(json.dumps(result),flush=True);raise
