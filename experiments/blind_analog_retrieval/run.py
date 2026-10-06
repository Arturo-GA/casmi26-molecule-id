"""E6 CPU: frozen spectral retrieval; graph labels are evaluation-only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import json,time,math,argparse
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from rdkit import Chem,RDLogger
ROOT=Path(__file__).resolve().parents[2]
E1=ROOT/'experiments/patterns_pilot/run_v3'
OUT=Path(__file__).parent/'results';OUT.mkdir(exist_ok=True)
KVALUES=[1,5,25,100]
def save(n,x):
    temp=OUT/(n+'.tmp');temp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');temp.replace(OUT/n)
def eligible(m):
    return m is not None and 3<=m.GetNumAtoms()<=80 and len(Chem.GetMolFrags(m))==1 and all(a.GetFormalCharge()==0 and a.GetAtomicNum()>1 for a in m.GetAtoms())
def signatures(m,min_core=8,max_group=4):
    """Dummy attachment atom retains the exact core substitution position."""
    if not eligible(m):return []
    n=m.GetNumAtoms();found=set()
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType()!=Chem.BondType.SINGLE:continue
        try:
            cut=Chem.FragmentOnBonds(m,[b.GetIdx()],addDummies=True,dummyLabels=[(0,0)])
            parts=Chem.GetMolFrags(cut,asMols=True,sanitizeFrags=True)
            if len(parts)!=2:continue
            for core,branch in [parts,parts[::-1]]:
                nc=sum(a.GetAtomicNum()>1 for a in core.GetAtoms());nb=sum(a.GetAtomicNum()>1 for a in branch.GetAtoms())
                if nc<min_core or nc/n<.7 or not 1<=nb<=max_group:continue
                found.add((Chem.MolToSmiles(core),Chem.MolToSmiles(branch),nb))
        except Exception:pass
    # Virtual hydrogen substitution: replace ONE explicit H by a dummy atom.
    if n>=min_core:
        expanded=Chem.AddHs(m)
        for a in m.GetAtoms():
            if a.GetTotalNumHs()==0:continue
            hs=[v.GetIdx() for v in expanded.GetAtomWithIdx(a.GetIdx()).GetNeighbors() if v.GetAtomicNum()==1]
            if not hs:continue
            try:
                rw=Chem.RWMol(expanded);rw.ReplaceAtom(hs[0],Chem.Atom(0))
                core=Chem.RemoveHs(rw.GetMol());Chem.SanitizeMol(core)
                found.add((Chem.MolToSmiles(core),'*[H]',0))
            except Exception:pass
    return [dict(core=a,group=b,group_atoms=c) for a,b,c in sorted(found)]
def build_labels(manifest,reference_keys,query_keys):
    info={r['key']:r for r in manifest};ref_index=defaultdict(list);all_signatures={}
    for i,k in enumerate(reference_keys+query_keys):
        ss=signatures(Chem.MolFromSmiles(info[k]['smiles']));all_signatures[k]=ss
        if i<len(reference_keys):
            for s in ss:ref_index[s['core']].append((i,s['group'],s['group_atoms']))
        if i%1000==0:print('Structural labels',i,'/',len(reference_keys)+len(query_keys),flush=True)
    positives=[];relations=[]
    for k in query_keys:
        matched={}
        for s in all_signatures[k]:
            for ref,group,size in ref_index.get(s['core'],[]):
                if group==s['group']:continue
                evidence=dict(reference_index=ref,core=s['core'],reference_group=group,query_group=s['group'],reference_group_atoms=size,query_group_atoms=s['group_atoms'])
                order=(max(size,s['group_atoms']),size+s['group_atoms'],s['core'],group)
                if ref not in matched or order<matched[ref][0]:matched[ref]=(order,evidence)
        positives.append(sorted(matched));relations.append([matched[r][1] for r in sorted(matched)])
    result=dict(reference_keys=reference_keys,query_keys=query_keys,positives=positives,relations=relations,definition='one bond; attached group 0-4 heavy atoms; retained rooted core >=8 and >=70%',queries_with_signatures=sum(bool(all_signatures[k]) for k in query_keys),references_with_signatures=sum(bool(all_signatures[k]) for k in reference_keys))
    save('labels.json',result);return result
def probability_hit(population,positives,draws):
    if positives==0 or draws<=0:return 0.
    draws=min(int(draws),int(population))
    if draws>population-positives:return 1.
    return float(-math.expm1(sum(math.log1p(-positives/(population-i)) for i in range(draws))))
def score_hits(scores,positive_indices):
    """Exact expected hit@k within score ties. No arbitrary tie ordering."""
    if not positive_indices:return {str(k):0. for k in KVALUES}
    values=np.round(np.asarray(scores,dtype=float),8)
    best=float(values[positive_indices].max());above=int(np.sum(values>best));ties=int(np.sum(values==best));good=int(np.sum(values[positive_indices]==best))
    return {str(k):probability_hit(ties,good,min(k-above,ties)) for k in KVALUES}
def normalize(x):
    x=np.asarray(x,dtype=np.float32);return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def retrieve(reference_inputs,query_inputs):
    """No keys, graphs, formulas, labels or true sites available to this function."""
    for name,columns in [('joint',slice(0,3000)),('mz',slice(0,1500)),('neutral_loss',slice(1500,3000))]:
        reference=normalize(reference_inputs[:,columns]);query=normalize(query_inputs[:,columns])
        for start in range(0,len(query),128):
            yield name,start,query[start:start+128]@reference.T
    for start in range(0,len(query_inputs),128):
        scores=-np.abs(query_inputs[start:start+128,3000,None]-reference_inputs[None,:,3000])
        yield 'precursor',start,scores
def summarize(rows,labels):
    metrics={}
    for panel in ['validation','evaluation','np_eval']:
        ids=[i for i,r in enumerate(rows) if r['split']==panel];covered=[i for i in ids if rows[i]['positive_references']>0]
        report=dict(queries=len(ids),covered_queries=len(covered),coverage=len(covered)/len(ids),positive_pairs=sum(rows[i]['positive_references'] for i in ids));metrics[panel]=report
        for subset,selected in [('all',ids),('covered',covered)]:
            report[subset]=dict(n=len(selected))
            if not selected:continue
            for arm in ['joint','mz','neutral_loss','precursor','uniform']:
                report[subset][arm]={str(k):float(np.mean([rows[i][arm][str(k)] for i in selected])) for k in KVALUES}
        if not covered:continue
        parent={i:i for i in covered}
        def find(i):
            while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
            return i
        seen={}
        for i in covered:
            for ref in labels['positives'][i]:
                if ref in seen:parent[find(i)]=find(seen[ref])
                else:seen[ref]=i
        groups=defaultdict(list)
        for i in covered:groups[find(i)].append(i)
        groups=list(groups.values());report['independent_components']=len(groups)
        report['interpretation']='descriptive_only' if len(covered)<30 else 'exploratory_fixed_library'
        if len(groups)<10:continue
        rng=np.random.default_rng(20261004)
        for control in ['mz','precursor']:
            sums=np.array([sum(rows[i]['joint']['25']-rows[i][control]['25'] for i in g) for g in groups]);counts=np.array([len(g) for g in groups]);draws=[]
            for _ in range(2000):
                sample=rng.integers(len(groups),size=len(groups));draws.append(sums[sample].sum()/counts[sample].sum())
            report['covered_joint_vs_'+control]=dict(delta_hit25=float(sums.sum()/counts.sum()),ci95=np.quantile(draws,[.025,.975]).tolist())
    save('metrics.json',metrics);return metrics
def main():
    import rdkit
    assert rdkit.__version__=='2026.03.3';RDLogger.DisableLog('rdApp.*');start=time.monotonic()
    save('status.json',dict(status='RUNNING',gpu=False))
    manifest=json.loads((E1/'split_manifest.json').read_text())['molecules'];info={r['key']:r for r in manifest}
    with np.load(E1/'prepared_data.npz') as f:
        keys=f['keys'].tolist();inputs=f['inputs'].astype(np.float32);train=f['train'];qi=np.concatenate([f['validation'],f['evaluation'],f['np_eval']])
    reference_keys=[keys[int(i)] for i in train];query_keys=[keys[int(i)] for i in qi]
    assert not set(reference_keys)&set(query_keys)
    assert all(info[k]['split']=='train' for k in reference_keys)
    assert inputs.shape[1]==3005 and np.isfinite(inputs).all()
    label_path=OUT/'labels.json'
    labels=json.loads(label_path.read_text()) if label_path.exists() else build_labels(manifest,reference_keys,query_keys)
    assert labels['reference_keys']==reference_keys and labels['query_keys']==query_keys
    print('Coverage',dict(Counter(info[k]['split'] for k,p in zip(query_keys,labels['positives']) if p)),flush=True)
    rows=[dict(query=k,split=info[k]['split'],positive_references=len(labels['positives'][i]),uniform={str(n):probability_hit(len(train),len(labels['positives'][i]),n) for n in KVALUES}) for i,k in enumerate(query_keys)]
    top_indices={name:np.zeros((len(qi),100),np.int32) for name in ['joint','mz','neutral_loss','precursor']}
    top_scores={name:np.zeros((len(qi),100),np.float32) for name in top_indices}
    previous=None
    for arm,offset,scores in retrieve(inputs[train],inputs[qi]):
        if arm!=previous:print('Ranking arm',arm,flush=True);previous=arm
        for j,s in enumerate(scores):
            i=offset+j;rows[i][arm]=score_hits(s,labels['positives'][i])
            top=np.argsort(-np.round(s.astype(float),8),kind='stable')[:100]
            top_indices[arm][i]=top;top_scores[arm][i]=s[top]
    save('per_query.json',rows)
    np.savez_compressed(OUT/'retrieved_top100.npz',reference_keys=np.array(reference_keys),query_keys=np.array(query_keys),**{name+'_indices':v for name,v in top_indices.items()},**{name+'_scores':v for name,v in top_scores.items()})
    metrics=summarize(rows,labels)
    save('status.json',dict(status='COMPLETE',seconds=time.monotonic()-start,gpu=False,references=len(train),queries=len(qi)))
    print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
