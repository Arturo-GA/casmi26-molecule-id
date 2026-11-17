"""Check effective degree/level/mass-preserving edge controls, without spectra."""
import collections as C
import hashlib, json, random, statistics, time
from pathlib import Path
import census as common

HERE=Path(__file__).resolve().parent
CPU0,WALL0=time.process_time(),time.monotonic()
MAX_PAIRS=100_000
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def opportunities(edges,nodes):
    e=sorted(edges);out=[];tested=0
    for i,(a,x) in enumerate(e):
        for b,y in e[i+1:]:
            tested+=1
            if tested>MAX_PAIRS:return out,False,tested-1
            if a==b or x==y or nodes[a][0]!=nodes[b][0] or nodes[x][0]!=nodes[y][0]:continue
            ma,mx,mb,my=nodes[a][1],nodes[x][1],nodes[b][1],nodes[y][1]
            if ma==mb or mx==my:continue
            if ma<=mx or mb<=my or ma<=my or mb<=mx:continue
            if (a,y) in edges or (b,x) in edges:continue
            out.append((a,x,b,y))
    return out,True,tested
def desc(edges,nodes):
    return sorted((nodes[a][0],nodes[x][0],nodes[a][1],nodes[x][1]) for a,x in edges)
def invariant(edges,original,nodes):
    assert len(edges)==len(original)
    assert C.Counter(a for a,x in edges)==C.Counter(a for a,x in original)
    assert C.Counter(x for a,x in edges)==C.Counter(x for a,x in original)
    assert all(nodes[x][0]==nodes[a][0]+1 for a,x in edges)
    assert all(nodes[a][1]>nodes[x][1] for a,x in edges-original)
    seen={0}
    for a,x in sorted(edges,key=lambda e:nodes[e[0]][0]):
        assert a in seen;seen.add(x)
    assert len(seen)==len(nodes)

def main():
    summary=json.loads((HERE/'summary.json').read_text())
    source=HERE/'data/metadata.jsonl'
    assert common.sha(source)==summary['metadata_sha256']
    sm={r['source_smiles']:r['metric_key'] for r in json.loads((HERE/'data/structure_mapping.json').read_text())}
    trees={}
    for line in source.open(encoding='utf-8'):
        r=json.loads(line);tk=tuple(r.get(x) for x in ('dataset_id','feature_id','inchikey','adduct','polarity','charge'))
        t=trees.setdefault(tk,{'roots':[],'paths':set(),'metric_key':sm[r['smiles']]})
        if r['clean_ms2']:t['roots'].append(r['precursor_mz'])
        if r['valid_path']:t['paths'].add((r['ms_level'],tuple(r['msn_precursor_mzs'])))
    counts=C.Counter();seedstats=[C.Counter() for _ in range(19)];rows=[];changed_ids=set();eligible_ids=set()
    for tk,t in sorted(trees.items(),key=lambda x:str(x[0])):
        common.guard()
        if not t['roots']:counts['trees_without_clean_root']+=1;continue
        nodes=[(2,statistics.median(t['roots']))];index={};edges=set()
        for p in sorted(t['paths']):
            n,route=p
            if n==3:parent=0
            else:
                parent=index.get((n-1,route[:-1]))
                if parent is None:continue
            idx=len(nodes);index[p]=idx;nodes.append((n,route[-1]));edges.add((parent,idx))
        if not edges:counts['trees_without_connected_children']+=1;continue
        counts['trees_examined']+=1;counts['edges']+=len(edges);counts['nodes_including_roots']+=len(nodes)
        counts['original_nondescending_edges']+=sum(nodes[a][1]<=nodes[x][1] for a,x in edges)
        eligible_ids.add(t['metric_key'])
        initial,complete,comparisons=opportunities(edges,nodes)
        counts['initial_valid_swaps']+=len(initial);counts['initial_censored_trees']+=not complete
        if initial:counts['trees_with_initial_opportunity']+=1
        original_hash=digest(sorted(edges));original_desc=digest(desc(edges,nodes));nulls=[]
        for seed in range(19):
            rng=random.Random(int(digest([tk,seed]),16));current=set(edges);performed=0;null_complete=True
            for step in range(5):
                options,done,checks=opportunities(current,nodes)
                if not done:null_complete=False;break
                if not options:break
                a,x,b,y=options[rng.randrange(len(options))]
                current.remove((a,x));current.remove((b,y));current.add((a,y));current.add((b,x));performed+=1
            invariant(current,edges,nodes)
            gh=digest(sorted(current));dh=digest(desc(current,nodes))
            changed=current!=edges;effective=dh!=original_desc
            added=len(current-edges)
            seedstats[seed]['trees']+=1;seedstats[seed]['changed_trees']+=changed;seedstats[seed]['effective_descriptor_trees']+=effective
            seedstats[seed]['changed_edges']+=added;seedstats[seed]['censored_trees']+=not null_complete
            if effective:changed_ids.add(t['metric_key'])
            nulls.append({'seed':seed,'swaps':performed,'complete':null_complete,'graph_sha256':gh,'descriptor_sha256':dh,'changed_edges':added,'effective':effective})
        unique_desc={x['descriptor_sha256'] for x in nulls if x['effective']}
        counts['trees_with_any_effective_null']+=bool(unique_desc)
        counts['trees_with_19_unique_effective_nulls']+=len(unique_desc)==19
        rows.append({'tree':tk,'metric_key':t['metric_key'],'nodes':len(nodes),'edges':len(edges),'initial_valid_swaps':len(initial),
                     'initial_complete':complete,'initial_pair_checks':comparisons,'original_graph_sha256':original_hash,
                     'original_descriptor_sha256':original_desc,'unique_effective_nulls':len(unique_desc),'nulls':nulls})
    common.save('data/null_census_per_tree.json',rows)
    result={'scope':'metadata controls feasibility; no learner/score','counts':dict(counts),'metric_identities_examined':len(eligible_ids),
            'metric_identities_with_effective_null':len(changed_ids),'per_seed':[dict(seed=i,**dict(s)) for i,s in enumerate(seedstats)],
            'unique_effective_nulls_histogram':common.counter(C.Counter(r['unique_effective_nulls'] for r in rows)),
            'all_invariants_pass':True,'source_metadata_sha256':summary['metadata_sha256'],'code_sha256':common.sha(__file__),
            'helper_sha256':common.sha(HERE/'census.py'),'protocol_sha256':common.sha(HERE/'NULL_PROTOCOL.txt'),
            'per_tree_sha256':common.sha(HERE/'data/null_census_per_tree.json'),
            'resources':{'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,'peak_working_set_bytes':common.guard(),'cpu_cores':1,'gpu_hours':0,'cloud_usd':0},
            'interpretation':'Only opportunity-preserving graph alteration; new edges are not certified chemically plausible. No19biologicalreplicates.'}
    common.save('null_summary.json',result)
    print(json.dumps({k:result[k] for k in ('counts','metric_identities_examined','metric_identities_with_effective_null','unique_effective_nulls_histogram','resources')}))

if __name__=='__main__':main()
