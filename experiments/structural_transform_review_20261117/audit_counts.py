"""TS01 cached structural-pair audit without RDKit or source spectra."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import collections as C
import hashlib,itertools,json,sys,time
from pathlib import Path
CPU0=time.process_time();HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SRC=ROOT/'experiments/structural_transform_pairs_20261117';DATA=SRC/'data'
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
limits.MEMORY_LIMIT=512*1024**2;CONTROL=limits.resource_limits()
import numpy as np
CAP=0.
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,v):
    assert not p.exists();p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def guard():
    assert time.process_time()-CPU0<CAP
    return limits.memory()
def draw(s,m):return int(hashlib.sha256(s.encode()).hexdigest(),16)%m
def main():
    global CAP
    s=load(SRC/'SUMMARY.json');f=load(SRC/'FREEZE.json')
    assert s['status']=='COMPLETE_DATA_INSUFFICIENT' and s['parent_unknown']==0
    CAP=min(10.,180-s['cpu_seconds']-1.);assert CAP>1.
    assert sha(SRC/'FREEZE.json')==s['freeze_sha256'] and sha(SRC/'census.py')==f['code_sha256'] and sha(SRC/'PROTOCOL.txt')==f['protocol_sha256']
    assert f['source_sha256']=='4155b772debf09aed83cd552f8e9e9121435d11ddca7fb06b998bb36556d45dd'
    for name,h in s['outputs'].items():assert sha(DATA/name)==h
    pins={str(p.relative_to(ROOT)):sha(p) for p in [SRC/'SUMMARY.json',SRC/'FREEZE.json',*[DATA/n for n in s['outputs']]]}
    save(HERE/'FREEZE.json',{'before_cached_values':True,'audit_sha256':sha(Path(__file__)),'protocol_sha256':sha(HERE/'PROTOCOL.txt'),'inputs':pins,'audit_cpu_cap_seconds':CAP})
    records=[json.loads(x) for x in (DATA/'parents.jsonl').read_text(encoding='utf-8').splitlines()]
    part=load(DATA/'partition.json');opportunities=load(DATA/'query_opportunities.json');pairarray=np.load(DATA/'positive_pairs.npy',allow_pickle=False)
    assert len(records)==4096 and [r['index'] for r in records]==list(range(4096))
    assert len({r['key'] for r in records})==4096 and all(r['status']=='COMPLETE' for r in records)
    split={int(k):v for k,v in part['split'].items()};component={int(k):v for k,v in part['component'].items()}
    assert set(split)==set(component)==set(range(4096));bycomponent=C.defaultdict(list)
    for i,c in component.items():bycomponent[c].append(i)
    for c,members in bycomponent.items():
        assert c==min(records[i]['key'] for i in members)
        expected='heldout' if draw('TS01|split|'+c,5)==0 else 'train'
        assert all(split[i]==expected for i in members)
    anchors=[i for i,r in enumerate(records) if split[i]=='heldout' and draw('TS01|role|'+r['key'],2)==0]
    queries=[i for i,r in enumerate(records) if split[i]=='heldout' and draw('TS01|role|'+r['key'],2)==1]
    assert part['anchors']==anchors and part['queries']==queries and not set(anchors)&set(queries)
    cores=C.defaultdict(dict);decompositions=0;parents_with=0
    for i,r in enumerate(records):
        guard();assert len({tuple(v) for v in r['decompositions']})==len(r['decompositions'])
        decompositions+=len(r['decompositions']);parents_with+=bool(r['decompositions'])
        for core,var in r['decompositions']:cores[core].setdefault(i,set()).add(var)
    expectedpairs=set();traincores=set();compatible=set();acq=[set(r['acquisitions']) for r in records]
    for core,bucket in cores.items():
        guard();assert len({component[i] for i in bucket})==1
        for i,j in itertools.combinations(sorted(bucket),2):
            if any(a!=b for a in bucket[i] for b in bucket[j]):
                expectedpairs.add((i,j));assert component[i]==component[j] and split[i]==split[j]
                if acq[i]&acq[j]:
                    compatible.add((i,j))
                    if split[i]=='train':traincores.add(core)
    pairs={tuple(map(int,r)) for r in pairarray}
    assert pairarray.shape==(len(pairs),2) and pairs==expectedpairs
    assert all(0<=a<b<4096 for a,b in pairs)
    assert len(pairs)==s['positive_pairs_structural'] and len(compatible)==s['positive_pairs_acquisition_compatible']
    trainpairs=sum(split[i]=='train' for i,j in compatible)
    assert trainpairs==s['train_positive_pairs_compatible'] and len(compatible)-trainpairs==s['heldout_positive_pairs_compatible']
    assert len(traincores)==s['train_positive_core_port_signatures']
    assert len(cores)==s['unique_core_port_signatures'] and sum(len(v)>1 for v in cores.values())==s['core_port_signatures_shared_by_multiple_identities']
    assert decompositions==s['counts']['decompositions'] and parents_with==s['counts']['parents_with_decomposition']
    assert len(bycomponent)==s['components'] and max(map(len,bycomponent.values()))==s['largest_component']
    assert len(anchors)==s['heldout_anchor_identities'] and len(queries)==s['heldout_query_identities']
    assert sum(v=='train' for v in split.values())==s['train_identities'] and sum(v=='heldout' for v in split.values())==s['heldout_identities']
    observed={r['index']:r for r in opportunities};assert len(observed)==len(queries) and set(observed)==set(queries)
    eligible=[];positive_queries=0;negative_queries=0
    for i in queries:
        guard();poss=0;negs=0
        for j in anchors:
            if acq[i]&acq[j]:
                if tuple(sorted((i,j))) in pairs:poss+=1
                else:negs+=1
        ok=poss>0 and negs>=25;r=observed[i]
        assert r=={'index':i,'component':component[i],'positive_anchors':poss,'negative_anchors':negs,'eligible':ok}
        if ok:eligible.append(i)
        positive_queries+=poss>0;negative_queries+=negs>=25
    groups=len({component[i] for i in eligible})
    assert len(eligible)==s['eligible_heldout_queries'] and groups==s['eligible_heldout_components']
    assert positive_queries==s['heldout_queries_with_positive_anchor'] and negative_queries==s['heldout_queries_with_25_negative_anchors']
    gate=trainpairs>=300 and len(traincores)>=50 and len(eligible)>=100 and groups>=20
    assert s['gate_pass']==gate==False
    for rel,h in pins.items():guard();assert sha(ROOT/rel)==h
    mem=guard();cpu=time.process_time()-CPU0
    out={'status':'PASS_INDEPENDENT_CACHED_AGGREGATE_AUDIT','decision':'DATA_INSUFFICIENT','parents':4096,'decompositions':decompositions,'positive_pairs':len(pairs),'compatible_pairs':len(compatible),'train_compatible_pairs':trainpairs,'train_core_signatures':len(traincores),'heldout_queries':len(queries),'eligible_heldout_queries':len(eligible),'eligible_components':groups,'partition_and_roles_verified':True,'gate_verified':True,'chemistry_calls':0,'original_spectra_read':False,'development_read':False,'census_cpu_seconds':s['cpu_seconds'],'audit_cpu_seconds':cpu,'combined_with_finalization_reserve_seconds':s['cpu_seconds']+cpu+1,'memory':mem,'gpu_used':False,'freeze_sha256':sha(HERE/'FREEZE.json')}
    save(HERE/'VALIDATION.json',out);print(json.dumps(out,allow_nan=False))
if __name__=='__main__':
    try:main()
    except Exception as e:
        print(json.dumps({'status':'AUDIT_STOPPED','error_type':type(e).__name__,'no_identifiers_printed':True}));raise SystemExit(1)
