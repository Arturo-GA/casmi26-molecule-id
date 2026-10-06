"""Restricted E4 diagnostic. CPU only; frozen protocol, no test-set access."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for v in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[v]='1'
import json,hashlib,time,itertools
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from rdkit import Chem,RDLogger
from rdkit.Chem import Descriptors
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).parent/'results'
OUT.mkdir(exist_ok=True)
def save(name,x):(OUT/name).write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def stable(x):return int.from_bytes(hashlib.sha256(str(x).encode()).digest()[:8],'big')
def signatures(m):
    result=[]
    for a in m.GetAtoms():
        if a.GetDegree()!=1 or a.GetFormalCharge()!=0:continue
        bond=a.GetBonds()[0]
        if bond.GetBondType()!=Chem.BondType.SINGLE:continue
        # Reparse after removal to recalculate hydrogens on the remaining core.
        rw=Chem.RWMol(m);rw.RemoveAtom(a.GetIdx())
        try:
            core=rw.GetMol();Chem.SanitizeMol(core)
            smi=Chem.MolToSmiles(core)
            if '.' not in smi:result.append((smi,a.GetIdx(),a.GetAtomicNum()))
        except Exception:pass
    return result
def fragments(m):
    n=m.GetNumAtoms();adj=[set() for _ in range(n)]
    edges=[]
    for b in m.GetBonds():
        a,c=b.GetBeginAtomIdx(),b.GetEndAtomIdx();adj[a].add(c);adj[c].add(a)
        if not b.GetIsAromatic():edges.append((a,c))
    # Bound unusually large molecules before combinatorial work.
    if len(edges)>80:return []
    found=set()
    for depth in [1,2]:
        for cuts in itertools.combinations(edges,depth):
            blocked={frozenset(e) for e in cuts};unseen=set(range(n))
            while unseen:
                stack=[min(unseen)];component=set()
                while stack:
                    a=stack.pop()
                    if a not in unseen:continue
                    unseen.remove(a);component.add(a)
                    stack.extend(b for b in adj[a] if b in unseen and frozenset((a,b)) not in blocked)
                if 0<len(component)<n:found.add(tuple(sorted(component)))
    pt=Chem.GetPeriodicTable();hm=pt.GetMostCommonIsotopeMass(1)
    masses=[(pt.GetMassForIsotope(a.GetAtomicNum(),a.GetIsotope()) if a.GetIsotope() else pt.GetMostCommonIsotopeMass(a.GetAtomicNum()))+a.GetTotalNumHs()*hm for a in m.GetAtoms()]
    return [(sum(masses[i] for i in f),f) for f in sorted(found)]
def clean(mz,intensity,prec):
    mz=np.asarray(mz,float);it=np.asarray(intensity,float)
    ok=np.isfinite(mz)&np.isfinite(it)&(it>0)&(mz>1)&(mz<prec-2)
    mz=mz[ok];it=it[ok]
    if len(it):it/=it.max()
    return mz,it
def align(a,b,delta):
    ma,ia=a;mb,ib=b;candidates=[]
    for i,m in enumerate(ma):
        for shifted in [False,True]:
            target=m+delta*shifted
            hits=np.flatnonzero(np.abs(mb-target)<=max(.005,abs(target)*20e-6))
            for j in hits:candidates.append((float(np.sqrt(ia[i]*ib[j])),i,int(j),shifted))
    useda=set();usedb=set();out=[]
    for w,i,j,s in sorted(candidates,key=lambda x:(-x[0],x[1],x[2],x[3])):
        if i not in useda and j not in usedb:
            useda.add(i);usedb.add(j);out.append((w,i,j,s))
    return out
def top1(scores,truth):
    ties=np.flatnonzero(np.isclose(scores,np.max(scores),rtol=0,atol=1e-12))
    return float(sum(i in truth for i in ties)/len(ties))
def localize(m,reference,query,delta,positive,seed):
    pairs=align(reference,query,delta);fs=fragments(m);n=m.GetNumAtoms()
    scores=np.zeros(n);control=np.zeros(n);records=[]
    proton=1.007276466621;hydrogen=1.00782503223
    for w,i,j,shifted in pairs:
        peak=reference[0][i];annotations=[]
        for mass,f in fs:
            if any(abs(mass+(proton if positive else -proton)+h*hydrogen-peak)<=max(.005,peak*20e-6) for h in range(-2,3)):
                annotations.append(f)
        if not annotations:continue
        inclusion=np.zeros(n)
        for f in annotations:inclusion[list(f)]+=1/len(annotations)
        records.append((w,inclusion,shifted))
        scores+=w*(inclusion if shifted else 1-inclusion)
    rng=np.random.default_rng(seed)
    # Average over 100 permutations to reduce control Monte Carlo noise.
    labels=np.array([r[2] for r in records],bool)
    control_accuracy_scores=[]
    for _ in range(100):
        control=np.zeros(n)
        for (w,inclusion,_),s in zip(records,rng.permutation(labels)):
            control+=w*(inclusion if s else 1-inclusion)
        control_accuracy_scores.append(control)
    return scores,control_accuracy_scores,dict(aligned=len(pairs),shifted=sum(p[3] for p in pairs),annotated=len(records),annotated_shifted=sum(r[2] for r in records),fragments=len(fs))
def main():
    start=time.monotonic();RDLogger.DisableLog('rdApp.*')
    molecules=json.loads((ROOT/'experiments/patterns_pilot/run_v3/split_manifest.json').read_text())['molecules']
    info={r['key']:r for r in molecules}
    spectra=json.loads((ROOT/'experiments/energy_pairs/results/pair_manifest.json').read_text())
    meta={r['key']:r for r in spectra if r['adduct'] in ['[M+H]+','[M-H]-']}
    mols={k:Chem.MolFromSmiles(info[k]['smiles']) for k in meta}
    cores=defaultdict(list)
    for k,m in mols.items():
        if any(a.GetFormalCharge()!=0 for a in m.GetAtoms()) or m.GetNumAtoms()>80:continue
        for core,site,element in signatures(m):cores[core].append((k,site,element))
    candidates=defaultdict(list);reject=Counter()
    for core,group in cores.items():
        refs=[r for r in group if info[r[0]]['split']=='train']
        queries=[r for r in group if info[r[0]]['split']!='train']
        for q in queries:
            for r in refs:
                if q[2]==r[2]:continue
                qm,rm=meta[q[0]],meta[r[0]]
                if any(qm[v]!=rm[v] for v in ['adduct','mode','instrument','source']):reject['conditions']+=1;continue
                shared=sorted(set([qm['low'],qm['high']])&set([rm['low'],rm['high']]))
                if not shared:reject['energy']+=1;continue
                # Fix highest shared energy before viewing spectral evidence.
                energy=shared[-1]
                qr=qm['high_row' if energy==qm['high'] else 'low_row']
                rr=rm['high_row' if energy==rm['high'] else 'low_row']
                candidates[q[0]].append(dict(query=q[0],reference=r[0],site=r[1],query_site=q[1],query_row=qr,reference_row=rr,energy=energy,core=core))
    selected=[min(v,key=lambda r:stable((r['reference'],r['site'],r['core']))) for k,v in sorted(candidates.items())]
    save('pair_manifest.json',selected)
    print('Structural pairs',len(selected),'panels',dict(Counter(info[r['query']]['split'] for r in selected)),flush=True)
    wanted={r[v] for r in selected for v in ['query_row','reference_row']};raw={};offset=0
    if wanted:
        for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=8192,columns=['ms2_mzs','ms2_normalized_intensities','precursor_mz']):
            ids=sorted(i for i in wanted if offset<=i<offset+batch.num_rows)
            if ids:
                for i,row in zip(ids,batch.take(np.array(ids)-offset).to_pylist()):raw[i]=row
            offset+=batch.num_rows
    results=[]
    for ordinal,r in enumerate(selected):
        a=raw[r['reference_row']];b=raw[r['query_row']];m=mols[r['reference']]
        delta=float(b['precursor_mz']-a['precursor_mz'])
        expected=Descriptors.ExactMolWt(mols[r['query']])-Descriptors.ExactMolWt(m)
        if abs(delta-expected)>max(.01,abs(b['precursor_mz'])*20e-6) or abs(delta)<.02:
            reject['precursor_mass_mismatch']+=1;continue
        ranks=list(Chem.CanonicalRankAtoms(m,breakTies=False))
        truth={i for i,v in enumerate(ranks) if v==ranks[r['site']]}
        aa=clean(a['ms2_mzs'],a['ms2_normalized_intensities'],a['precursor_mz'])
        bb=clean(b['ms2_mzs'],b['ms2_normalized_intensities'],b['precursor_mz'])
        score,controls,audit=localize(m,aa,bb,delta,meta[r['reference']]['mode']=='positive',stable('control:'+r['query']))
        terminal=sorted({s[1] for s in signatures(m)})
        terminal_truth={i for i,aidx in enumerate(terminal) if aidx in truth}
        out=dict(query=r['query'],reference=r['reference'],split=info[r['query']]['split'],true_sites=sorted(truth),heavy_atoms=m.GetNumAtoms(),delta=delta,top1=top1(score,truth),random_top1=len(truth)/m.GetNumAtoms(),shuffled_top1=float(np.mean([top1(s,truth) for s in controls])),**audit)
        out.update(terminal_candidates=len(terminal),terminal_top1=top1(score[terminal],terminal_truth),terminal_random_top1=len(terminal_truth)/len(terminal),terminal_shuffled_top1=float(np.mean([top1(s[terminal],terminal_truth) for s in controls])))
        results.append(out)
        if ordinal%10==0:print('Evaluated',ordinal+1,'/',len(selected),flush=True)
    save('per_query.json',results)
    metrics={}
    for split in ['validation','evaluation','np_eval']:
        rs=[r for r in results if r['split']==split];n=len(rs)
        metrics[split]=dict(n=n)
        if not n:continue
        for v in ['top1','random_top1','shuffled_top1','terminal_top1','terminal_random_top1','terminal_shuffled_top1']:metrics[split][v]=float(np.mean([r[v] for r in rs]))
        metrics[split]['with_annotated_shifted']=sum(r['annotated_shifted']>0 for r in rs)
        # Bootstrap by shared structural core to account for related queries.
        core_by_query={r['query']:r['core'] for r in selected}
        groups=defaultdict(list)
        for r in rs:groups[core_by_query[r['query']]].append(r)
        blocks=list(groups.values());rng=np.random.default_rng(20261004)
        metrics[split]['independent_cores']=len(blocks)
        if len(blocks)<10:
            metrics[split]['uncertainty']='Insufficient independent cores; no confidence interval reported.'
            continue
        for control in ['random_top1','shuffled_top1']:
            draws=[]
            for _ in range(2000):
                sampled=[r for i in rng.integers(len(blocks),size=len(blocks)) for r in blocks[i]]
                draws.append(np.mean([r['top1']-r[control] for r in sampled]))
            metrics[split]['difference_vs_'+control]=dict(mean=float(np.mean([r['top1']-r[control] for r in rs])),ci95=np.quantile(draws,[.025,.975]).tolist())
    save('metrics.json',metrics)
    save('audit.json',dict(eligible_molecules=len(mols),selected_pairs=len(selected),evaluated_pairs=len(results),rejections=dict(reject),source='E3 sampled spectra only',np_limitation='No training reference from np-only source is expected; zero coverage is not a negative accuracy result.'))
    save('status.json',dict(status='COMPLETE',seconds=time.monotonic()-start,gpu=False))
    print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
