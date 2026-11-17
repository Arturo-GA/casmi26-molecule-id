"""SL04 fixed-pool relational diagnostic. Review PROTOCOL.txt before running."""
import census as C  # Chemistry helpers only; main() is not executed.
import collections
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

HERE,ROOT,OUT=C.HERE,C.ROOT,C.OUT
SL01=C.SL01
R10=ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload'
PUBLIC=ROOT/'research/review_20261116/public/mathleteutd/casmi26-0-492-test-set-network-rerank.source.txt'
SEEDS=list(range(17,36));FRACTIONS=[0.10,0.25,0.50,1.00]
LAM,TAU,TOL=0.35,0.6,0.0101
FPGEN=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)

def convert(x):
    if isinstance(x,dict):return {str(k):convert(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [convert(v) for v in x]
    if isinstance(x,np.generic):return x.item()
    return x
def save(name,obj):return C.save(name,convert(obj))
def z(v):
    v=np.asarray(v,float)
    return (v-v.mean())/(v.std()+1e-9) if len(v) else v
def pack(ranking):return dict(ranking=list(ranking),slots25=list(ranking[:25])+[None]*max(0,25-len(ranking)))
def fuse_queries(frame,mids):
    spectra={}
    for (mid,adduct),group in frame[frame.molecule_id.isin(mids)].groupby(['molecule_id','adduct']):
        if adduct not in ('[M+H]+','[M-H]-'):continue
        precursor=float(np.median(group.precursor_mz))
        masses=np.concatenate([np.asarray(x,float) for x in group.ms2_mzs])
        intensities=np.concatenate([np.asarray(x,float)/max(float(np.max(x)) if len(x) else 1.,1e-9) for x in group.ms2_normalized_intensities])
        valid=np.isfinite(masses)&np.isfinite(intensities)&(intensities>0)&(masses<precursor-1.5)
        masses,intensities=masses[valid],intensities[valid]
        if not len(masses):continue
        unique,inverse=np.unique(np.round(masses,2),return_inverse=True)
        weights=np.zeros(len(unique));np.maximum.at(weights,inverse,intensities)
        top=np.argsort(-weights)[:120];masses=unique[top];weights=np.sqrt(weights[top]);order=np.argsort(masses)
        spectra.setdefault(mid,{})[adduct]=(masses[order],(weights/max(np.linalg.norm(weights),1e-12))[order],precursor)
    return spectra
def modified_cosine(a,b):
    ma,wa,pa=a;mb,wb,pb=b;matches=[]
    for i in range(len(ma)):
        for offset in (0.,pa-pb):
            lo,hi=np.searchsorted(mb,ma[i]-offset-TOL),np.searchsorted(mb,ma[i]-offset+TOL,'right')
            matches.extend((float(wa[i]*wb[j]),i,j) for j in range(lo,hi))
    matches.sort(reverse=True);used_a,used_b=set(),set();score=0.;chosen=[]
    for value,i,j in matches:
        if i in used_a or j in used_b:continue
        used_a.add(i);used_b.add(j);score+=value;chosen.append((i,j))
    assert score<=1+1e-10 and len(chosen)==len(used_a)==len(used_b)
    return float(score),len(chosen)
def graph(spectra,mids):
    edges=[]
    for i,u in enumerate(mids):
        C.guard()
        for v in mids[i+1:]:
            best=None
            for ad in sorted(set(spectra.get(u,{}))&set(spectra.get(v,{}))):
                score,n=modified_cosine(spectra[u][ad],spectra[v][ad])
                if n>=6 and score>=TAU and (best is None or score>best['cosine']):
                    best=dict(u=u,v=v,cosine=score,n_matches=n,adduct=ad)
            if best:edges.append(best)
    return edges
def adjacency(mids,edges):
    adjacent={m:[] for m in mids}
    for e in edges:
        assert e['u']!=e['v']
        adjacent[e['u']].append((e['v'],e['cosine']));adjacent[e['v']].append((e['u'],e['cosine']))
    return {m:sorted(v) for m,v in adjacent.items()}
def forest(mids,edges):
    root={m:m for m in mids}
    def find(x):
        while root[x]!=x:root[x]=root[root[x]];x=root[x]
        return x
    selected=[]
    for e in sorted(edges,key=lambda x:(-x['cosine'],x['u'],x['v'])):
        a,b=find(e['u']),find(e['v'])
        if a!=b:root[a]=b;selected.append(e)
    assert len(selected)==len(mids)-len(C.components(mids,[(e['u'],e['v']) for e in edges]))
    return selected
def features(inventory,source):
    feat={}
    for mid,cc in inventory.items():
        for c in cc:
            feat[(mid,c['key'])]=dict(aa=c['aa'],formula=c['formula'],
                parents=frozenset(p['parent_key'] for p in c['decompositions']),
                sites=frozenset(p['signature'] for p in c['decompositions']),
                fp=FPGEN.GetFingerprint(Chem.MolFromSmiles(source[mid][c['key']]['smiles'])))
    return feat
def compatible(a,b,kind):
    if kind=='morgan':return float(DataStructs.TanimotoSimilarity(a['fp'],b['fp']))
    if a['aa']==b['aa']:return 0.
    return float(bool(a['parents']&b['parents'])) if kind=='parent' else float(bool(a['sites']&b['sites']))
def permuted(feat,blocks,seed):
    altered=dict(feat);changed=[];mapping=[]
    for block in blocks:
        mid=block['molecule_id'];keys=sorted(block['candidate_keys'])
        token='|'.join([str(seed),mid,block['parent_key'],block['aa'],block['formula']])
        rng=np.random.default_rng(int(hashlib.sha256(token.encode()).hexdigest()[:16],16))
        original=[feat[(mid,k)]['sites'] for k in keys];order=rng.permutation(len(keys))
        for j,key in enumerate(keys):
            old=feat[(mid,key)];sites=original[int(order[j])]
            assert old['parents']=={block['parent_key']} and old['aa']==block['aa'] and old['formula']==block['formula']
            altered[(mid,key)]=dict(old,sites=sites)
            mapping.append((mid,key,sorted(sites)))
            if sites!=old['sites']:changed.append((mid,key))
        assert sorted(tuple(sorted(s)) for s in original)==sorted(tuple(sorted(altered[(mid,k)]['sites'])) for k in keys)
    digest=hashlib.sha256(json.dumps(mapping,sort_keys=True).encode()).hexdigest()
    return altered,dict(seed=seed,changed_candidates=len(changed),changed_queries=len({m for m,k in changed}),mapping_sha256=digest)
def distributions(local):
    output={}
    for mid,ranking in local.items():
        keys=ranking[:5];weights=1/np.arange(1,len(keys)+1,dtype=float)
        if len(weights):weights/=weights.sum()
        output[mid]=list(zip(keys,weights.tolist()))
    return output
def rerank(local,adjacent,feat,kind,anchor_values=None,identities=None):
    base_distributions=distributions(local);ranks={};scores={};anchor_counts={}
    for mid,ranking in local.items():
        C.guard();network=np.zeros(len(ranking));used=[]
        for other,w in adjacent[mid]:
            if not local[other]:continue
            supplied=anchor_values and other in anchor_values and other!=mid and identities[other]!=identities[mid]
            neighbor=[(anchor_values[other],1.)] if supplied else base_distributions[other]
            if supplied:used.append(other)
            for i,key in enumerate(ranking):
                network[i]+=w**4*sum(p*compatible(feat[(mid,key)],feat[(other,k)],kind) for k,p in neighbor)
        final=z(-np.log(np.arange(1,len(ranking)+1,dtype=float)))+LAM*z(network)
        order=np.argsort(-final,kind='stable')
        ranks[mid]=pack([ranking[int(i)] for i in order])
        scores[mid]=dict(local_order=ranking,network=network.tolist(),final=final.tolist())
        anchor_counts[mid]=dict(effective_neighbor_anchors=len(used),anchor_neighbors=used)
        assert set(ranks[mid]['ranking'])==set(ranking) and len(ranks[mid]['ranking'])==len(ranking)
        assert len(ranks[mid]['slots25'])==25
    return ranks,scores,anchor_counts
def metrics(predictions,truth,mids):
    ranks=[]
    for mid in mids:
        ranking=predictions[mid]['ranking'];key=truth[mid]
        ranks.append(ranking.index(key)+1 if key in ranking else 0)
    a=np.asarray(ranks)
    return dict(n=len(mids),top1=int(np.sum(a==1)),top25=int(np.sum((a>0)&(a<=25))),
        mrr25=float(np.mean(np.where((a>0)&(a<=25),1/np.maximum(a,1),0))) if len(a) else None)
def gains(pred,base,truth):
    gained=[];lost=[]
    for mid in base:
        b=bool(base[mid]['ranking']) and base[mid]['ranking'][0]==truth[mid]
        a=bool(pred[mid]['ranking']) and pred[mid]['ranking'][0]==truth[mid]
        if a and not b:gained.append(mid)
        if b and not a:lost.append(mid)
    return dict(top1_gained=gained,top1_lost=lost)
def relation_oracle(local,feat,truth,anchors):
    eligible={m for m,k in truth.items() if k in local[m]};edges=[];adj={m:[] for m in local}
    for i,u in enumerate(sorted(eligible)):
        for v in sorted(eligible)[i+1:]:
            if truth[u]!=truth[v] and compatible(feat[(u,truth[u])],feat[(v,truth[v])],'site'):
                edges.append((u,v));adj[u].append(v);adj[v].append(u)
    output={};support={}
    for mid,ranking in local.items():
        neighbors=[v for v in adj[mid] if v in anchors and v!=mid and truth[v]!=truth[mid]]
        viable=[k for k in ranking if neighbors and all(compatible(feat[(mid,k)],feat[(v,truth[v])],'site') for v in neighbors)]
        if neighbors:assert truth[mid] in viable
        output[mid]=pack(viable+[k for k in ranking if k not in set(viable)] if viable else ranking)
        support[mid]=dict(anchor_neighbors=neighbors,viable_candidates=len(viable),has_useful_anchor=bool(neighbors))
    return output,dict(edges=edges,eligible_queries=sorted(eligible),support=support)
def checks():
    # A local rank2 can be promoted by a compatible external anchor under the fixed scorer.
    local={'u':[f'u{i}' for i in range(10)],'v':['v0']}
    feat={('u',k):dict(aa='A',parents={f'P{i}'},sites={f'S{i}'}) for i,k in enumerate(local['u'])}
    feat[('v','v0')]=dict(aa='B',parents={'P1'},sites={'S1'})
    result,_,counts=rerank(local,{'u':[('v',1.)],'v':[('u',1.)]},feat,'site',{'u':'u1','v':'v0'},{'u':'u1','v':'v0'})
    assert result['u']['ranking'][0]=='u1' and counts['u']['anchor_neighbors']==['v']
    # Same signature is transitive; AA-distinct is not. Mass closure adds nothing.
    a=dict(aa='A',parents={'P'},sites={'S'});b=dict(aa='B',parents={'P'},sites={'S'});c=dict(a)
    assert compatible(a,b,'site') and compatible(b,c,'site') and not compatible(a,c,'site')
    assert (200.-100.)+(300.-200.)+(100.-300.)==0.
    ma=np.array([100.,100.005]);wa=np.ones(2)/np.sqrt(2)
    score,n=modified_cosine((ma,wa,200.),(np.array([100.]),np.array([1.]),200.))
    assert n==1 and abs(score-1/np.sqrt(2))<1e-10
    return dict(status='PASS',synthetic_anchor_promotes_local_rank2=True,no_self_anchor=True,
        aa_distinct_nontransitive_counterexample=True,mass_closure_not_chemical_evidence=True,one_to_one_collision=True)

def main():
    C.guard();save('TESTS.json',checks())
    inventory=json.loads((OUT/'chemistry_inventory.json').read_text(encoding='utf-8'))
    blocks=json.loads((OUT/'permutation_blocks.json').read_text(encoding='utf-8'))
    source_rows=json.loads((SL01/'candidate_scores.json').read_text(encoding='utf-8'))
    source={m:{c['key']:c for c in cc} for m,cc in source_rows.items()}
    old=json.loads((SL01/'predictions.json').read_text(encoding='utf-8'))
    local={m:old[m]['one_to_one']['ranking'] for m in sorted(inventory)}
    mids=sorted(local);assert len(mids)==67 and sum(map(len,local.values()))==1820
    for mid in mids:assert set(local[mid])==set(source[mid])
    frame=pd.read_parquet(R10/'queries.parquet')
    spectra=fuse_queries(frame,mids);edges=graph(spectra,mids);adj=adjacency(mids,edges)
    tree_edges=forest(mids,edges);tree_adj=adjacency(mids,tree_edges)
    feat=features(inventory,source)
    manifest=dict(protocol_sha256=C.sha(HERE/'PROTOCOL.txt'),code_sha256=C.sha(__file__),census_code_sha256=C.sha(HERE/'census.py'),
        chemistry_inventory_sha256=C.sha(OUT/'chemistry_inventory.json'),census_sha256=C.sha(OUT/'census.json'),
        local_predictions_sha256=C.sha(SL01/'predictions.json'),candidate_scores_sha256=C.sha(SL01/'candidate_scores.json'),
        query_sha256=C.sha(R10/'queries.parquet'),public_n1c_source_sha256=C.sha(PUBLIC),seeds=SEEDS,anchor_fractions=FRACTIONS,
        graph_parameters=dict(tau=TAU,tolerance=TOL,min_matches=6,top_peaks=120),lam=LAM,
        local_source='SL01 one-to-one full frozen pool; not B* or public top25',labels_accessed=False)
    save('MANIFEST.json',manifest);save('spectral_graph.json',dict(edges=edges,forest_edges=tree_edges,
        spectra_nodes=len(spectra),components=C.components(mids,[(e['u'],e['v']) for e in edges]),
        query_degrees={m:len(adj[m]) for m in mids}))
    predictions={'LOCAL':{m:pack(r) for m,r in local.items()}};score_records={};permutation_info=[];permutations={}
    for arm,kind,graph_adj in [('MORGAN','morgan',adj),('PARENT','parent',adj),('SITE','site',adj),('SITE_FOREST','site',tree_adj)]:
        predictions[arm],score_records[arm],_=rerank(local,graph_adj,feat,kind)
    for seed in SEEDS:
        pf,info=permuted(feat,blocks,seed);permutations[seed]=pf;permutation_info.append(info)
        predictions[f'SITE_NULL_{seed}'],_,_=rerank(local,adj,pf,'site')
    save('permutation_audit.json',dict(permutations=permutation_info,
        distinct_global_mappings=len({i['mapping_sha256'] for i in permutation_info}),
        distinct_prediction_sets=len({hashlib.sha256(json.dumps(predictions[f'SITE_NULL_{s}'],sort_keys=True).encode()).hexdigest() for s in SEEDS})))
    predpath=save('inferred_predictions.json',predictions);scorepath=save('inferred_scores.json',score_records)
    save('INFERRED_FREEZE.json',dict(predictions_sha256=C.sha(predpath),scores_sha256=C.sha(scorepath),
        graph_sha256=C.sha(OUT/'spectral_graph.json'),manifest_sha256=C.sha(OUT/'MANIFEST.json'),
        cpu_seconds=time.process_time()-C.CPU_START,query_answer_association_read=False,
        caveat='Already-observed, outcome-selected development cases; not blind evaluation.'))
    print('INFERRED_FROZEN','edges',len(edges),'nodes_with_edges',sum(bool(adj[m]) for m in mids),flush=True)

    # Privileged stages only after freezing all inferred rankings.
    label_rows=json.loads((R10/'labels.json').read_text(encoding='utf-8'))
    truth={r['molecule_id']:r['key'] for r in label_rows if r['molecule_id'] in local}
    assert set(truth)==set(local)
    identities=truth
    eligible=sorted([m for m in mids if truth[m] in local[m]],key=lambda m:hashlib.sha256(('SL04-anchor-v1|'+m).encode()).hexdigest())
    oracle_predictions={};oracle_metadata={};oracle_scores={}
    for fraction in FRACTIONS:
        count=math.ceil(fraction*len(eligible));anchors={m:truth[m] for m in eligible[:count]}
        tag=f'{fraction:.2f}'
        for kind in ['parent','site']:
            arm=f'SPECTRAL_ORACLE_{kind.upper()}_{tag}'
            oracle_predictions[arm],oracle_scores[arm],usage=rerank(local,adj,feat,kind,anchors,identities)
            oracle_metadata[arm]=dict(global_anchor_queries=list(anchors),usage=usage)
        arm=f'RELATION_ORACLE_{tag}'
        oracle_predictions[arm],meta=relation_oracle(local,feat,truth,anchors)
        oracle_metadata[arm]=dict(global_anchor_queries=list(anchors),**meta)
    anchors={m:truth[m] for m in eligible};corrupted=dict(anchors);changed=[];not_possible=[]
    for mid in eligible[:math.ceil(0.25*len(eligible))]:
        alternatives=[k for k in local[mid] if k!=truth[mid]]
        if alternatives:corrupted[mid]=alternatives[0];changed.append(mid)
        else:not_possible.append(mid)
    arm='PERTURBED_ANCHORS_SITE'
    oracle_predictions[arm],oracle_scores[arm],usage=rerank(local,adj,feat,'site',corrupted,identities)
    oracle_metadata[arm]=dict(corrupted_anchor_queries=changed,uncorruptible_queries=not_possible,usage=usage)
    for seed in SEEDS:
        arm=f'ORACLE_SITE_NULL_{seed}'
        oracle_predictions[arm],_,usage=rerank(local,adj,permutations[seed],'site',anchors,identities)
        oracle_metadata[arm]=dict(usage=usage)
    opath=save('oracle_predictions.json',oracle_predictions);mpath=save('oracle_metadata.json',oracle_metadata)
    save('ORACLE_FREEZE.json',dict(predictions_sha256=C.sha(opath),metadata_sha256=C.sha(mpath),
        labels_sha256=C.sha(R10/'labels.json'),cpu_seconds=time.process_time()-C.CPU_START,
        oracle_information='Known labels used for other-molecule anchors; RELATION_ORACLE also uses target truth to supply correct relations.'))
    groups=json.loads((SL01/'MANIFEST.json').read_text(encoding='utf-8'))['panel_groups']
    all_predictions={**predictions,**oracle_predictions};metric_table={}
    for arm,pred in all_predictions.items():
        metric_table[arm]=dict(groups={g:metrics(pred,truth,mm) for g,mm in groups.items()},**gains(pred,predictions['LOCAL'],truth))
    max_null_mrr=max(metric_table[f'SITE_NULL_{s}']['groups']['union']['mrr25'] for s in SEEDS)
    union=lambda arm:metric_table[arm]['groups']['union']
    gates=dict(top1_above_local=union('SITE')['top1']>union('LOCAL')['top1'],top1_above_morgan=union('SITE')['top1']>union('MORGAN')['top1'],
        mrr_above_local=union('SITE')['mrr25']>union('LOCAL')['mrr25'],mrr_above_morgan=union('SITE')['mrr25']>union('MORGAN')['mrr25'],
        mrr_above_parent=union('SITE')['mrr25']>union('PARENT')['mrr25'],mrr_above_all_nulls=union('SITE')['mrr25']>max_null_mrr,
        no_local_top1_losses=len(metric_table['SITE']['top1_lost'])==0)
    per_query=[]
    for mid in mids:
        ranks={}
        for arm,pred in all_predictions.items():
            ll=pred[mid]['ranking'];ranks[arm]=ll.index(truth[mid])+1 if truth[mid] in ll else 0
        per_query.append(dict(molecule_id=mid,true_key=truth[mid],pool_size=len(local[mid]),spectral_degree=len(adj[mid]),ranks=ranks))
    save('per_query.json',per_query);save('metrics.json',metric_table)
    C.guard();census=json.loads((OUT/'census.json').read_text(encoding='utf-8'))
    summary=dict(inferred_decision='GO_NEXT_DIAGNOSTIC' if all(gates.values()) else 'NO_GO_INFERRED',gates=gates,
        inferred_metrics={arm:union(arm) for arm in ['LOCAL','MORGAN','PARENT','SITE','SITE_FOREST']},max_site_null_mrr25=max_null_mrr,
        spectral_edges=len(edges),forest_edges=len(tree_edges),queries_with_spectral_neighbors=sum(bool(adj[m]) for m in mids),
        pool_reachable=len(eligible),eligible_anchor_queries=eligible,duplicate_truth_identities=len(truth)-len(set(truth.values())),
        oracle_metrics={arm:union(arm) for arm in oracle_predictions if not arm.startswith('ORACLE_SITE_NULL')},
        oracle_site_null_mrr_range=[min(union(f'ORACLE_SITE_NULL_{s}')['mrr25'] for s in SEEDS),max(union(f'ORACLE_SITE_NULL_{s}')['mrr25'] for s in SEEDS)],
        resources=dict(cpu_seconds=time.process_time()-C.CPU_START,wall_seconds=time.monotonic()-C.WALL_START,max_observed_rss_mib=C.MAX_RSS/1024**2,
            census_cpu_seconds=census['resources']['cpu_seconds'],e03_total_cpu_seconds=census['resources']['cpu_seconds']+time.process_time()-C.CPU_START,
            cpu_cores=1,gpu=False,cloud_cost_usd=0),
        limitations=['Selected retrospective panel; no new holdout','Full frozen Claude pool and SL01 local rank, not B*',
            'N1c adaptation, no training','Forest ablation changes degrees/votes; no causal cycle gain',
            'Signature equality alone transitive; AA-distinct and multifirma may add constraints not solved here',
            'Oracle relation graph uses target truth and is not deployable'])
    save('summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        save('RUN_INCOMPLETE.json',dict(error=repr(e),cpu_seconds=time.process_time()-C.CPU_START,wall_seconds=time.monotonic()-C.WALL_START));raise
