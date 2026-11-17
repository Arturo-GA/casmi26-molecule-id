"""One fixed public-development MSn relationship diagnostic; never reads reserves."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import collections as C
import ctypes
import functools
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
import zlib

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'msn_supervision_20261116'
sys.path.insert(0,str(SOURCE))
import census as common
import null_census as nulls
import numpy as np
from scipy import sparse as sp
from scipy.linalg import cho_factor,cho_solve
from rdkit import Chem,DataStructs,__version__
from rdkit.Chem import rdFingerprintGenerator

CPU0,WALL0=time.process_time(),time.monotonic()
RES=(0.01,0.1,1.0)
NODE_BINS=16384
NODE_DIM=9*NODE_BINS
PAIR_BINS=65536
PAIR_DIM=3*PAIR_BINS
ARMS=('A','Cbag','Cedge','Cperm0','Cperm1','Cperm2')
TIE=1e-12

def save(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def guard():
    m=common.Mem();m.cb=ctypes.sizeof(m)
    assert common.meminfo(common.handle,ctypes.byref(m),m.cb)
    assert m.peak_ws < 1800*1024**2, 'memory cap'
    assert time.process_time()-CPU0+1.125 < 895, 'CPU cap'
    return m.peak_ws

def normrow(x):
    x=x.tocsr()
    norm=np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    inv=np.divide(1.0,norm,out=np.zeros_like(norm),where=norm>0)
    return x.multiply(inv[:,None]).tocsr()

def pool(matrix,method):
    assert matrix.shape[0]>0
    if method=='mean':
        weights=sp.csr_matrix(np.full((1,matrix.shape[0]),1/matrix.shape[0]))
        return (weights@matrix).tocsr()
    assert method=='max'
    return matrix.max(axis=0).tocsr()

@functools.lru_cache(maxsize=300000)
def hashbin(bin_value):
    return zlib.crc32(str(bin_value).encode())%NODE_BINS

def encoded_spectrum(peaks,precursor,root):
    arr=np.asarray(peaks,dtype=np.float64)
    assert arr.ndim==2 and arr.shape[1]==2 and len(arr)>0
    assert np.isfinite(arr).all() and (arr>0).all()
    mz=arr[:,0];p=arr[:,1]/arr[:,1].sum();sqrtp=np.sqrt(p)
    channel_values=[]
    absolute=np.append(mz,precursor);absolute_w=np.append(sqrtp,1.)
    for width in RES: channel_values.append((absolute,absolute_w,width))
    for width in RES: channel_values.append((precursor-mz,sqrtp,width))
    if root:
        a,b=np.triu_indices(len(mz),k=1)
        losses=np.abs(mz[a]-mz[b]);weights=sqrtp[a]*sqrtp[b]
        for width in RES: channel_values.append((losses,weights,width))
    cols=[];values=[]
    for channel,(mass,weight,width) in enumerate(channel_values):
        bins=np.floor(mass/width+0.5).astype(np.int64)
        uniq,inv=np.unique(bins,return_inverse=True)
        sums=np.bincount(inv,weights=weight,minlength=len(uniq))
        bucket=C.defaultdict(float)
        for value,w in zip(uniq,sums):bucket[hashbin(int(value))]+=float(w)
        length=math.sqrt(sum(v*v for v in bucket.values()))
        if length:
            for col,w in bucket.items():cols.append(channel*NODE_BINS+col);values.append(w/length)
    out=sp.csr_matrix((values,([0]*len(cols),cols)),shape=(1,NODE_DIM),dtype=np.float64)
    return normrow(out)

def relation_counts(nodes,edges):
    counts=C.Counter()
    for parent,child in edges:
        level,pm=nodes[parent];_,cm=nodes[child]
        for channel,width in enumerate(RES):
            pb=math.floor(pm/width+0.5);cb=math.floor(cm/width+0.5);db=math.floor((pm-cm)/width+0.5)
            token=f'{level}|{pb}|{cb}|{db}'.encode()
            col=channel*PAIR_BINS+zlib.crc32(token)%PAIR_BINS
            counts[col]+=1
    return counts

def counter_matrix(counters):
    rows=[];cols=[];values=[]
    for i,counter in enumerate(counters):
        for col,value in counter.items():rows.append(i);cols.append(col);values.append(float(value))
    matrix=sp.csr_matrix((values,(rows,cols)),shape=(len(counters),PAIR_DIM),dtype=np.float64)
    channels=[normrow(matrix[:,i*PAIR_BINS:(i+1)*PAIR_BINS]) for i in range(3)]
    return normrow(sp.hstack(channels,format='csr'))

def feature_kernel(matrix):
    x=normrow(matrix)
    k=(x@x.T).toarray()
    return (k+k*k)/2

def norm_kernel(k):
    d=np.sqrt(np.maximum(np.diag(k),0))
    inv=np.divide(1.0,d,out=np.zeros_like(d),where=d>0)
    return k*inv[:,None]*inv[None,:]

def neutral_metrics(scores,true_index,keys):
    values=np.asarray(scores,dtype=np.float64)
    true=values[true_index]
    better=int(np.sum(values>true+TIE))
    tied=int(np.sum(np.abs(values-true)<=TIE))
    assert tied>=1
    top1=1/tied if better==0 else 0.
    mrr=float(np.mean(1/np.arange(better+1,better+tied+1,dtype=np.float64)))
    # Only for audit; expected-tie metrics determine the gate.
    maximum=values.max()
    leaders=[i for i,x in enumerate(values) if abs(x-maximum)<=TIE]
    selected=min(leaders,key=lambda i:hashlib.sha256(('E09-tie|'+keys[i]).encode()).hexdigest())
    return {'top1_expected':top1,'mrr_expected':mrr,'top1_strict':int(better==0 and tied==1),
            'top1_deterministic':int(selected==true_index),'true_tie_size':tied,'strictly_better':better}

def checks():
    n=[(2,500.),(3,340.),(3,270.),(4,140.),(4,80.)]
    original={(0,1),(0,2),(1,3),(2,4)}
    swapped={(0,1),(0,2),(1,4),(2,3)}
    nulls.invariant(swapped,original,n)
    allpairs={(a,b) for a in range(len(n)) for b in range(len(n)) if n[b][0]==n[a][0]+1}
    bag0=relation_counts(n,allpairs);bag1=relation_counts(n,allpairs)
    assert bag0==bag1
    rr=counter_matrix([relation_counts(n,original),relation_counts(n,swapped)])
    assert (rr[0]-rr[1]).nnz>0
    vector=encoded_spectrum([[100.,3.],[170.,1.]],250.,True)
    one=sp.vstack([vector]);two=sp.vstack([vector,vector])
    for method in ('mean','max'):assert np.allclose(pool(one,method).toarray(),pool(two,method).toarray())
    for k in (2,3):
        mm=neutral_metrics([0.]*k,0,[str(i) for i in range(k)])
        assert abs(mm['top1_expected']-1/k)<1e-14
        assert abs(mm['mrr_expected']-sum(1/i for i in range(1,k+1))/k)<1e-14
    # Tie at ranks 2,3: mean reciprocals, not reciprocal mean rank.
    assert abs(neutral_metrics([1.,0.,0.],1,['a','b','c'])['mrr_expected']-(1/2+1/3)/2)<1e-14
    return {'bag_unchanged_graph_changed':True,'duplicate_view_same_pool':True,
            'expected_ties_k2_k3_and_ranks23':True}

def trees_and_rows(identities):
    sm={r['source_smiles']:r['metric_key'] for r in json.loads((SOURCE/'data/structure_mapping.json').read_text())}
    trees={};row_hashes={}
    for line in (SOURCE/'data/metadata.jsonl').open(encoding='utf-8'):
        r=json.loads(line)
        tk=tuple(r.get(k) for k in ('dataset_id','feature_id','inchikey','adduct','polarity','charge'))
        t=trees.setdefault(tk,{'roots':[],'paths':C.defaultdict(list),'metric_key':sm[r['smiles']]})
        if r['clean_ms2']:t['roots'].append((r['row_1based'],float(r['precursor_mz'])))
        if r['valid_path']:t['paths'][(r['ms_level'],tuple(r['msn_precursor_mzs']))].append(r['row_1based'])
        row_hashes[r['row_1based']]=(r['peaks_sha256'],r['normalized_peaks_sha256'])
    audit={tuple(r['tree']):r for r in json.loads((SOURCE/'data/null_census_per_tree.json').read_text())}
    result=[];rows_to_node={};node_meta=[]
    for tk,t in sorted(trees.items(),key=lambda x:str(x[0])):
        if not t['roots'] or t['metric_key'] not in identities:continue
        nodes=[(2,statistics.median(m for _,m in t['roots']))]
        node_rows=[[row for row,_ in t['roots']]];index={};edges=set()
        for p,row_ids in sorted(t['paths'].items()):
            n,route=p;parent=0 if n==3 else index.get((n-1,route[:-1]))
            if parent is None:continue
            idx=len(nodes);index[p]=idx;nodes.append((n,route[-1]));node_rows.append(row_ids);edges.add((parent,idx))
        if not edges:continue
        expected=audit[tk]
        assert nulls.digest(sorted(edges))==expected['original_graph_sha256']
        assert nulls.digest(nulls.desc(edges,nodes))==expected['original_descriptor_sha256']
        permutations=[]
        for seed in (0,1,2):
            rng=random.Random(int(nulls.digest([tk,seed]),16));current=set(edges)
            for step in range(5):
                opts,complete,_=nulls.opportunities(current,nodes);assert complete
                if not opts:break
                a,x,b,y=opts[rng.randrange(len(opts))]
                current.remove((a,x));current.remove((b,y));current.add((a,y));current.add((b,x))
            nulls.invariant(current,edges,nodes)
            ne=expected['nulls'][seed]
            assert nulls.digest(sorted(current))==ne['graph_sha256']
            assert nulls.digest(nulls.desc(current,nodes))==ne['descriptor_sha256']
            permutations.append(current)
        global_nodes=[]
        for local_node,((level,mass),row_ids) in enumerate(zip(nodes,node_rows)):
            global_node=len(node_meta);global_nodes.append(global_node)
            node_meta.append({'metric_key':t['metric_key'],'level':level,'local_mass':mass,'rows':row_ids})
            for row in row_ids:
                assert row not in rows_to_node;rows_to_node[row]=global_node
        result.append({'metric_key':t['metric_key'],'nodes':nodes,'edges':edges,'permutations':permutations,
                       'global_nodes':global_nodes})
        guard()
    return result,rows_to_node,node_meta,row_hashes

def bootstrap_interval(values,component_ids,weights):
    groups=sorted(set(component_ids));lookup={c:i for i,c in enumerate(groups)}
    sums=np.zeros(len(groups));counts=np.zeros(len(groups))
    for value,component in zip(values,component_ids):
        idx=lookup[component];sums[idx]+=value;counts[idx]+=1
    draws=(weights@sums)/(weights@counts)
    return [float(x) for x in np.quantile(draws,[.025,.975])]

def summarize(rows,records):
    arm_values={a:{key:[] for key in ('top1_expected','mrr_expected','top1_strict','top1_deterministic')} for a in ARMS}
    arm_values['uniform']={key:[] for key in ('top1_expected','mrr_expected')}
    comps=[]
    for row in rows:
        comps.append(records[row['metric_key']]['component_id'])
        for arm in ARMS:
            for key in arm_values[arm]:arm_values[arm][key].append(row['metrics'][arm][key])
        k=len(row['candidates'])
        arm_values['uniform']['top1_expected'].append(1/k)
        arm_values['uniform']['mrr_expected'].append(sum(1/i for i in range(1,k+1))/k)
    result={'identities':len(rows),'components':len(set(comps)),
            'candidate_count_histogram':dict(sorted(C.Counter(len(r['candidates']) for r in rows).items())),
            'metrics':{a:{k:float(np.mean(v)) if v else None for k,v in vv.items()} for a,vv in arm_values.items()},
            'comparisons':{}}
    if not rows:return result
    groups=sorted(set(comps));rng=np.random.default_rng(20261117)
    draws=rng.integers(0,len(groups),size=(1000,len(groups)))
    weights=np.vstack([np.bincount(d,minlength=len(groups)) for d in draws])
    for other in ('A','Cbag','Cperm0','Cperm1','Cperm2','uniform'):
        compare={}
        for metric in ('top1_expected','mrr_expected'):
            diff=np.asarray(arm_values['Cedge'][metric])-np.asarray(arm_values[other][metric])
            compare[metric]={'delta_mean':float(diff.mean()),'positive_identities':int((diff>TIE).sum()),
                             'negative_identities':int((diff<-TIE).sum()),'ties':int((np.abs(diff)<=TIE).sum()),
                             'positive_sum':float(diff[diff>0].sum()),'negative_sum':float(diff[diff<0].sum()),
                             'component_bootstrap_95_descriptive':bootstrap_interval(diff,comps,weights)}
        if other!='uniform':
            real=np.asarray(arm_values['Cedge']['top1_strict']);control=np.asarray(arm_values[other]['top1_strict'])
            compare['strict_top1_gains']=int(((real==1)&(control==0)).sum())
            compare['strict_top1_losses']=int(((real==0)&(control==1)).sum())
        result['comparisons'][other]=compare
    return result

def main():
    assert __version__=='2026.03.3'
    part=json.loads((HERE/'PARTITION.json').read_text());assert part['status']=='FEASIBLE'
    assert common.sha(HERE/'data/identities.json')==part['identities_sha256']
    assert common.sha(HERE/'data/components.json')==part['components_sha256']
    assert common.sha(HERE/'partition.py')==part['code_sha256']
    assert common.sha(HERE/'PARTITION_PROTOCOL.txt')==part['protocol_sha256']
    for name,expected in part['source_sha256'].items():assert common.sha(SOURCE/'data'/name)==expected
    receipt=json.loads((SOURCE/'DOWNLOAD.json').read_text())
    raw=SOURCE/'data'/receipt['file'];assert common.sha(raw)==receipt['sha256']
    freeze={'protocol_sha256':common.sha(HERE/'PROTOCOL.txt'),'code_sha256':common.sha(__file__),
            'partition_sha256':common.sha(HERE/'PARTITION.json'),'input_sha256':receipt['sha256'],
            'source_helpers':{name:common.sha(SOURCE/name) for name in ('census.py','null_census.py')},
            'identities_sha256':part['identities_sha256'],'seeds':[0,1,2],'alpha':1.,
            'rdkit':__version__,'checks':checks(),'phase':'frozen_before_spectral_features_and_scores'}
    assert not (HERE/'FREEZE.json').exists(), 'one authorized run; explicit review required before repetition'
    save(HERE/'FREEZE.json',freeze)
    records={r['metric_key']:r for r in json.loads((HERE/'data/identities.json').read_text())}
    keys=sorted(k for k,r in records.items() if r['connected'] and r['unambiguous'])
    key_index={key:i for i,key in enumerate(keys)};n=len(keys)
    trees,rows_to_node,node_meta,row_hashes=trees_and_rows(key_index)
    node_views=[[] for _ in node_meta];seen_rows=[];used_hashes=C.Counter()
    for row,line in enumerate(raw.open(encoding='utf-8'),1):
        if row not in rows_to_node:continue
        r=json.loads(line);assert r['merge_type']!='ALL_MSN_TO_PSEUDO_MS2'
        assert common.hashpeaks(r['peaks'])==row_hashes[row][0]
        level=int(r['ms_level']);prec=float(r['precursor_mz']) if level==2 else float(r['msn_precursor_mzs'][-1])
        node=rows_to_node[row];assert level==node_meta[node]['level']
        node_views[node].append(encoded_spectrum(r['peaks'],prec,level==2))
        seen_rows.append(row);used_hashes[row_hashes[row][0]]+=1
        if len(seen_rows)%500==0:guard()
    assert len(seen_rows)==len(rows_to_node) and all(node_views)
    print(json.dumps({'phase':'features_rows','selected_rows':len(seen_rows),'nodes':len(node_meta),'cpu':time.process_time()-CPU0}),flush=True)
    node_vectors={}
    for method in ('mean','max'):
        pooled=[]
        for views in node_views:
            pooled.append(pool(sp.vstack(views,format='csr'),method))
        node_vectors[method]=sp.vstack(pooled,format='csr');guard()
    del node_views
    by_identity_depth=C.defaultdict(list)
    for idx,r in enumerate(node_meta):by_identity_depth[(r['metric_key'],r['level'])].append(idx)
    node_kernels=[];root_kernels=[]
    for level in range(2,6):
        for view_method in ('mean','max'):
            for node_method in ('mean','max'):
                rows=[]
                for key in keys:
                    selected=by_identity_depth.get((key,level),[])
                    rows.append(pool(node_vectors[view_method][selected],node_method) if selected else sp.csr_matrix((1,NODE_DIM)))
                matrix=sp.vstack(rows,format='csr')
                k=feature_kernel(matrix);node_kernels.append(k)
                if level==2:root_kernels.append(k)
                guard()
    # A receives exactly the same four root transformations as the level2 bag.
    ka=norm_kernel(sum(root_kernels)/len(root_kernels))
    knodes=norm_kernel(sum(node_kernels)/len(node_kernels))
    del node_vectors,node_kernels,root_kernels,matrix,rows
    pair_counts=[[C.Counter() for _ in keys] for _ in range(5)]
    changed_graph_trees=[0,0,0];changed_graph_edges=[0,0,0]
    for tree in trees:
        i=key_index[tree['metric_key']];nodes=tree['nodes'];edges=tree['edges']
        opportunities={(a,b) for a in range(len(nodes)) for b in range(len(nodes)) if nodes[b][0]==nodes[a][0]+1}
        pair_counts[0][i].update(relation_counts(nodes,opportunities))
        pair_counts[1][i].update(relation_counts(nodes,edges))
        for seed,current in enumerate(tree['permutations']):
            pair_counts[2+seed][i].update(relation_counts(nodes,current))
            changed_graph_trees[seed]+=current!=edges;changed_graph_edges[seed]+=len(current-edges)
        guard()
    pair_matrices=[counter_matrix(c) for c in pair_counts]
    del pair_counts
    feature_effective=[];distinct_alternatives=[]
    for i in range(n):
        real=pair_matrices[1][i]
        changed=[];hashes=set()
        for seed in (0,1,2):
            alt=pair_matrices[seed+2][i];delta=real-alt
            changed.append(bool(delta.nnz and np.max(np.abs(delta.data))>TIE))
            if changed[-1]:hashes.add(hashlib.sha256(alt.indices.tobytes()+alt.data.tobytes()).hexdigest())
        feature_effective.append(changed);distinct_alternatives.append(len(hashes))
    kbag=norm_kernel((ka+knodes+feature_kernel(pair_matrices[0]))/3)
    kernels={'A':ka,'Cbag':kbag}
    for j,arm in enumerate(('Cedge','Cperm0','Cperm1','Cperm2'),1):
        kernels[arm]=norm_kernel((kbag+feature_kernel(pair_matrices[j]))/2)
    del pair_matrices,knodes
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    fingerprints={};fp_digest=C.defaultdict(list)
    for key,record in records.items():
        mol=Chem.MolFromSmiles(record['canonical_smiles'][0]);assert mol is not None
        fp=generator.GetFingerprint(mol);array=np.zeros(2048,dtype=np.uint8);DataStructs.ConvertToNumpyArray(fp,array)
        fingerprints[key]=array.astype(np.float64)/np.linalg.norm(array)
        fp_digest[(record['formulas'][0],array.tobytes())].append(key)
    targets=np.vstack([fingerprints[k] for k in keys])
    train=np.asarray([i for i,k in enumerate(keys) if records[k]['split']=='train'])
    held=np.asarray([i for i,k in enumerate(keys) if records[k]['split']=='heldout'])
    assert len(train)==part['partitions']['train']['connected_unambiguous']
    assert len(held)==part['partitions']['heldout']['connected_unambiguous']
    train_components={records[keys[i]]['component_id'] for i in train}
    assert not train_components & {records[keys[i]]['component_id'] for i in held}
    feature_audit={'identities':n,'nodes':len(node_meta),'trees':len(trees),'selected_rows':len(seen_rows),
                   'repeated_exact_hash_groups':sum(v>1 for v in used_hashes.values()),
                   'graph_changed_trees':changed_graph_trees,'graph_changed_edges':changed_graph_edges,
                   'post_feature_effective_identities_per_seed':np.asarray(feature_effective).sum(axis=0).tolist(),
                   'post_feature_effective_any':sum(any(v) for v in feature_effective),
                   'post_feature_effective_all':sum(all(v) for v in feature_effective),
                   'distinct_effective_alternatives_histogram':dict(C.Counter(distinct_alternatives)),
                   'formula_fp_collision_groups':sum(len(v)>1 for v in fp_digest.values()),
                   'formula_fp_collision_identities':sum(len(v) for v in fp_digest.values() if len(v)>1),
                   'depth_node_counts':dict(C.Counter(r['level'] for r in node_meta)),
                   'kernel_sha256':{a:hashlib.sha256(k.tobytes()).hexdigest() for a,k in kernels.items()},
                   'kernel_effectiveness':{f'Cperm{seed}':{
                       'max_abs_train_train_delta':float(np.max(np.abs(kernels['Cedge'][np.ix_(train,train)]-kernels[f'Cperm{seed}'][np.ix_(train,train)]))),
                       'max_abs_heldout_train_delta':float(np.max(np.abs(kernels['Cedge'][np.ix_(held,train)]-kernels[f'Cperm{seed}'][np.ix_(held,train)])))} for seed in (0,1,2)},
                   'feature_inputs':'MS2 vs privileged MSn; no CE, structure/formula/IDs as spectral features',
                   'cpu_before_fit':time.process_time()-CPU0}
    save(HERE/'FEATURE_AUDIT.json',feature_audit)
    save(HERE/'data/feature_effectiveness.json',[{'metric_key':key,'effective':feature_effective[i],
         'distinct_effective_alternatives':distinct_alternatives[i]} for i,key in enumerate(keys)])
    save(HERE/'data/selected_rows.json',sorted(seen_rows))
    predictions={};fit_checks={}
    for arm,kernel in kernels.items():
        guard();gram=kernel[np.ix_(train,train)].copy();gram.flat[::len(train)+1]+=1.
        factor=cho_factor(gram,lower=True,check_finite=True)
        coefficients=cho_solve(factor,targets[train],check_finite=True)
        residual=np.max(np.abs(gram@coefficients-targets[train]));assert residual<1e-9
        pred=kernel[np.ix_(held,train)]@coefficients
        assert np.isfinite(pred).all()
        norms=np.linalg.norm(pred,axis=1);pred=np.divide(pred,norms[:,None],out=np.zeros_like(pred),where=norms[:,None]>0)
        predictions[arm]=pred;fit_checks[arm]={'max_solve_residual':float(residual),'finite':True}
        print(json.dumps({'phase':'fit','arm':arm,'cpu':time.process_time()-CPU0}),flush=True)
    score_rows=[]
    for held_i,i in enumerate(held):
        key=keys[i];record=records[key]
        if not record['ranking_eligible']:continue
        candidates=record['candidates'];candidate_fps=np.vstack([fingerprints[c] for c in candidates])
        score_rows.append({'metric_key':key,'component_id':record['component_id'],'candidates':candidates,
                           'feature_effective':feature_effective[i],
                           'scores':{arm:(candidate_fps@predictions[arm][held_i]).tolist() for arm in ARMS}})
    assert len(score_rows)==part['partitions']['heldout']['ranking_eligible']
    save(HERE/'data/all_scores.json',score_rows)
    scores_sha=common.sha(HERE/'data/all_scores.json')
    # Gate calculation begins only after every heldout score is serialized.
    for row in score_rows:
        ti=row['candidates'].index(row['metric_key'])
        row['metrics']={arm:neutral_metrics(row['scores'][arm],ti,row['candidates']) for arm in ARMS}
    save(HERE/'data/metrics.json',score_rows)
    primary=summarize(score_rows,records)
    effective=summarize([r for r in score_rows if any(r['feature_effective'])],records)
    sufficient=effective['identities']>=10 and effective['components']>=5
    dominance={name: all(all(value[metric]['delta_mean']>TIE for metric in ('top1_expected','mrr_expected')) for value in result['comparisons'].values())
               for name,result in (('primary',primary),('effective',effective))}
    result={'scope':'public development; oracle MSn and true formula; B* exposure UNKNOWN',
            'status':'PASS_DESCRIPTIVE' if sufficient and all(dominance.values()) else 'NO_PASS',
            'student_design_gate_passed':bool(sufficient and all(dominance.values())),
            'gate':{'effective_population_sufficient':sufficient,'dominance':dominance,'no_Bstar_integration':True},
            'primary':primary,'effective':effective,'fit_checks':fit_checks,
            'all_scores_sha256':scores_sha,'metrics_sha256':common.sha(HERE/'data/metrics.json'),
            'freeze_sha256':common.sha(HERE/'FREEZE.json'),'feature_audit_sha256':common.sha(HERE/'FEATURE_AUDIT.json'),
            'resources':{'cpu_seconds':time.process_time()-CPU0,'total_with_partition_cpu_seconds':time.process_time()-CPU0+part['resources']['cpu_seconds'],
                         'wall_seconds':time.monotonic()-WALL0,'peak_working_set_bytes':guard(),'cpu_cores':1,'gpu_hours':0,'cloud_usd':0},
            'limitations':['OTAVAPEP negative Orbitrap public development only','Formula-known closed candidate catalogue',
                           'Only165 heldout connected identities;59 ranking eligible','Partial edge perturbations, not independent replicates',
                           'Finite hashed descriptors and fixed ridge do not bound all usable relationship information',
                           'No student, unknown B* exposure, no competitive gain estimate']}
    assert common.sha(HERE/'data/all_scores.json')==scores_sha
    save(HERE/'SUMMARY.json',result)
    print(json.dumps({k:result[k] for k in ('status','gate','resources')}),flush=True)
    print(json.dumps({'primary':primary['metrics'],'effective':effective['metrics']}),flush=True)

if __name__=='__main__':main()
