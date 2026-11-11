"""Build fixed within-formula contrastive tasks, using R27 fit/validation only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from collections import defaultdict

def matches(query,ions):
    pos=np.minimum(np.searchsorted(ions,query),len(ions)-1);left=np.maximum(pos-1,0)
    pick=np.where(abs(ions[left]-query)<=abs(ions[pos]-query),left,pos)
    ok=abs(ions[pick]-query)<=np.maximum(.005,5e-6*np.maximum(query,ions[pick]));out=np.zeros(len(ions),np.uint8);out[pick[ok]]=1;return out

def main():
    start=time.monotonic();assert read(R27/'checks/development_audit.json')['status']=='PASS_COMPLETE_DEVELOPMENT_AUDIT'
    manifest=read(R27/'prepared_manifest.json')
    for name,digest in manifest['files'].items():assert sha(R27/name)==digest,name
    structures=read(R27/'inputs/structures.json');mfp=np.unpackbits(np.load(R27/'inputs/molecule_fp.npy'),axis=1).astype(bool)
    pools={role:defaultdict(list) for role in ['fit','validation']}
    for i,s in enumerate(structures):
        if s['role'] in pools:pools[s['role']][s['formula']].append(i)
    tasks=[]
    for role in ['fit','validation']:
        candidates=defaultdict(list)
        for f,ls in pools['fit'].items():candidates[f].extend(ls)
        if role=='validation':
            for f,ls in pools['validation'].items():candidates[f].extend(ls)
        for i,s in enumerate(structures):
            if s['role']!=role:continue
            others=[j for j in candidates[s['formula']] if j!=i]
            if not others:continue
            similarity={j:float(np.logical_and(mfp[i],mfp[j]).sum()/np.logical_or(mfp[i],mfp[j]).sum()) for j in others}
            chosen=sorted(others,key=lambda j:(-similarity[j],h(structures[j]['key'])))[:8]
            ordered=sorted([i,*chosen],key=lambda j:h(s['key']+':'+structures[j]['key']))
            tasks.append(dict(key=s['key'],molecule=i,role=role,formula=s['formula'],scaffold=s['scaffold'],fold=s['fold'],
                candidates=ordered,gold=ordered.index(i),max_tanimoto=max(similarity.values())))
    tasks.sort(key=lambda q:(q['role'],h(q['key'])));assert sum(q['role']=='fit' for q in tasks)==5373;assert sum(q['role']=='validation' for q in tasks)==670
    fitset={i for i,s in enumerate(structures) if s['role']=='fit'};valset={i for i,s in enumerate(structures) if s['role']=='validation'}
    assert not fitset&valset
    for q in tasks:
        assert q['fold'] in [2,3,4]
        if q['role']=='fit':assert set(q['candidates'])<=fitset
    assert not {structures[i]['scaffold'] for i in fitset}&{structures[i]['scaffold'] for i in valset}
    (HERE/'inputs').mkdir(parents=True,exist_ok=True);save(HERE/'inputs/tasks.json',tasks)
    save(HERE/'selection_freeze.json',dict(utc=utc(),protocol_sha256=sha(HERE/'PROTOCOL.txt'),source_manifest_sha256=sha(R27/'prepared_manifest.json'),tasks_sha256=sha(HERE/'inputs/tasks.json'),prepare_sha256=sha(Path(__file__))))
    off=np.load(R27/'inputs/offsets.npy');ions=np.load(R27/'inputs/ion_mass.npy',mmap_mode='r');v=np.load(R27/'inputs/views.npz');mz=v['mz'];vo=v['offsets'];vm=read(R27/'inputs/views.json');lookup={(r['molecule'],r['energy']):i for i,r in enumerate(vm)}
    qoffsets=[0];poffsets=[0];pair_mols=[];allions=[];allhits=[];peaks=[];audited=0;rng=np.random.default_rng(28001)
    sample=set(rng.choice(sum(len(q['candidates']) for q in tasks),256,replace=False).tolist());pair=0
    for q in tasks:
        queries=[]
        for energy in [20,40,60]:
            v=lookup[q['molecule'],energy];queries.append(mz[vo[v]:vo[v+1]])
        peaks.append([len(x) for x in queries])
        for ci in q['candidates']:
            a,b=off[ci:ci+2];mass=ions[a:b];hit=np.stack([matches(x,mass) for x in queries],axis=1)
            if pair in sample:
                for e,x in enumerate(queries):
                    dense=abs(x[:,None]-mass[None,:]);j=dense.argmin(1);ok=dense[np.arange(len(x)),j]<=np.maximum(.005,5e-6*np.maximum(x,mass[j]));check=np.zeros(len(mass),np.uint8);check[j[ok]]=1
                    np.testing.assert_array_equal(check,hit[:,e]);audited+=1
            allions.append(np.arange(a,b,dtype=np.int32));allhits.append(hit);poffsets.append(poffsets[-1]+len(mass));pair_mols.append(ci);pair+=1
        qoffsets.append(pair)
    arrays=dict(ion_ids=np.concatenate(allions),hits=np.concatenate(allhits),pair_offsets=np.array(poffsets,np.int64),query_offsets=np.array(qoffsets,np.int64),
        pair_molecules=np.array(pair_mols,np.int32),query_peaks=np.array(peaks,np.int32),gold=np.array([q['gold'] for q in tasks],np.int64))
    for name,value in arrays.items():np.save(HERE/'inputs'/f'{name}.npy',value,allow_pickle=False)
    report=dict(status='PASS_PREPARED_PAIRS',utc=utc(),seconds=time.monotonic()-start,fit_queries=5373,validation_queries=670,pairs=pair,ion_query_pairs=len(arrays['ion_ids']),
        independent_matching_conditions=audited,confirmation_queries_read=False,source_manifest_sha256=sha(R27/'prepared_manifest.json'),
        selection_sha256=sha(HERE/'selection_freeze.json'),files={str(p.relative_to(HERE)):sha(p) for p in (HERE/'inputs').iterdir() if p.is_file()},
        code={n:sha(HERE/n) for n in ['common.py','PROTOCOL.txt','prepare.py']})
    save(HERE/'prepared_manifest.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ['files','code']},indent=2),flush=True)

if __name__=='__main__':main()
