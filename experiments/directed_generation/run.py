"""E5: generate formula-constrained terminal substitutions, no oracle site."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import json,time,importlib.util
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from rdkit import Chem,RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).parent/'results';OUT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('e4b',ROOT/'experiments/modification_localization_expanded/run.py')
e4=importlib.util.module_from_spec(spec);spec.loader.exec_module(e4)
CANON=rdMolStandardize.TautomerEnumerator()
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def composition(m):return Counter(a.GetAtomicNum() for a in m.GetAtoms())
def generate(reference,query_composition,query_formula):
    """Only composition/formula of query, never its graph or true site."""
    rc=composition(reference)
    diff={z:query_composition[z]-rc[z] for z in set(rc)|set(query_composition)}
    diff={z:v for z,v in diff.items() if v}
    old=[z for z,v in diff.items() if v==-1];new=[z for z,v in diff.items() if v==1]
    if len(diff)!=2 or len(old)!=1 or len(new)!=1:return {},dict(reason='unsupported_composition_change')
    pool={};stats=Counter()
    for atom in reference.GetAtoms():
        if atom.GetAtomicNum()!=old[0] or atom.GetDegree()!=1 or atom.GetFormalCharge()!=0 or atom.GetBonds()[0].GetBondType()!=Chem.BondType.SINGLE:continue
        stats['sites_attempted']+=1
        rw=Chem.RWMol(reference);replacement=Chem.Atom(new[0]);rw.ReplaceAtom(atom.GetIdx(),replacement)
        try:
            m=rw.GetMol();Chem.SanitizeMol(m);Chem.RemoveStereochemistry(m)
            if rdMolDescriptors.CalcMolFormula(m)!=query_formula:stats['formula_rejected']+=1;continue
            m=CANON.Canonicalize(m)
            if rdMolDescriptors.CalcMolFormula(m)!=query_formula:stats['canonical_formula_rejected']+=1;continue
            key=Chem.MolToInchiKey(m).split('-')[0]
            if key not in pool:pool[key]=dict(key=key,smiles=Chem.MolToSmiles(m),sites=[])
            pool[key]['sites'].append(atom.GetIdx())
        except Exception:stats['sanitization_failed']+=1
    return pool,dict(stats)
def ranking(scores,keys,truth):
    if truth not in keys:return dict(top1=0.,mrr25=0.)
    values=np.round(np.array(scores,float),12);score=values[keys.index(truth)]
    above=int(np.sum(values>score));tied=int(np.sum(values==score))
    ranks=np.arange(above+1,above+tied+1,dtype=float)
    return dict(top1=float(above==0)/tied,mrr25=float(np.where(ranks<=25,1/ranks,0).mean()))
def summary(rows):
    metrics={}
    for panel in ['strict','cross_source']:
        metrics[panel]={}
        for split in ['validation','evaluation','np_eval']:
            rs=[r for r in rows if r['panel']==panel and r['split']==split]
            report=dict(n=len(rs));metrics[panel][split]=report
            if not rs:continue
            report.update(truth_generated=sum(r['truth_generated'] for r in rs),zero_candidates=sum(r['candidates']==0 for r in rs),single_candidate=sum(r['candidates']==1 for r in rs),ambiguous_queries=sum(r['candidates']>=2 for r in rs),median_candidates=float(np.median([r['candidates'] for r in rs])),max_candidates=max(r['candidates'] for r in rs))
            for subset,selected in [('all',rs),('ambiguous',[r for r in rs if r['candidates']>=2])]:
                scores=dict(n=len(selected));report[subset]=scores
                if not selected:continue
                for arm in ['spectra','uniform','shuffled']:
                    scores[arm]={metric:float(np.mean([r[arm][metric] for r in selected])) for metric in ['top1','mrr25']}
                parent=list(range(len(selected)))
                def find(i):
                    while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
                    return i
                seen={}
                for i,r in enumerate(selected):
                    for label in [('core',r['core']),('ref',r['reference'])]:
                        if label in seen:parent[find(i)]=find(seen[label])
                        else:seen[label]=i
                blocks=defaultdict(list)
                for i,r in enumerate(selected):blocks[find(i)].append(r)
                blocks=list(blocks.values());scores['components']=len(blocks)
                if len(blocks)<10:continue
                rng=np.random.default_rng(20261004)
                for arm in ['uniform','shuffled']:
                    for metric in ['top1','mrr25']:
                        sums=np.array([sum(r['spectra'][metric]-r[arm][metric] for r in b) for b in blocks]);counts=np.array([len(b) for b in blocks]);draws=[]
                        for _ in range(2000):
                            ids=rng.integers(len(blocks),size=len(blocks));draws.append(sums[ids].sum()/counts[ids].sum())
                        scores[metric+'_vs_'+arm]=dict(delta=float(sums.sum()/counts.sum()),ci95=np.quantile(draws,[.025,.975]).tolist())
    save('metrics.json',metrics);return metrics
def main():
    import rdkit
    assert rdkit.__version__=='2026.03.3';RDLogger.DisableLog('rdApp.*');start=time.monotonic()
    data=ROOT/'experiments/modification_localization_expanded/results'
    catalog=json.loads((data/'catalog.json').read_text());pairs=json.loads((data/'pair_manifest.json').read_text());raw=json.loads((data/'spectra.json').read_text())
    results=[];candidates={}
    for i,p in enumerate(pairs):
        reference=Chem.MolFromSmiles(catalog['references'][p['reference']]['smiles'])
        query=Chem.MolFromSmiles(catalog['queries'][p['query']]['smiles'])
        formula=rdMolDescriptors.CalcMolFormula(query)
        pool,audit=generate(reference,composition(query),formula)
        keys=sorted(pool);candidates[p['panel']+':'+p['query']]=[pool[k] for k in keys]
        a=raw[str(p['reference_row'])];b=raw[str(p['query_row'])]
        aa=e4.old.clean(a['ms2_mzs'],a['ms2_normalized_intensities'],a['precursor_mz']);bb=e4.old.clean(b['ms2_mzs'],b['ms2_normalized_intensities'],b['precursor_mz'])
        score,controls,_=e4.old.localize(reference,aa,bb,b['precursor_mz']-a['precursor_mz'],p['mode']=='positive',e4.stable('E4bcontrol:'+p['query']+p['panel']))
        spectra=ranking([max(score[pool[k]['sites']]) for k in keys],keys,p['query'])
        uniform=ranking([0.]*len(keys),keys,p['query'])
        shuffled=[ranking([max(s[pool[k]['sites']]) for k in keys],keys,p['query']) for s in controls]
        result=dict(query=p['query'],reference=p['reference'],panel=p['panel'],split=p['split'],core=p['core'],formula=formula,candidates=len(keys),truth_generated=p['query'] in pool,spectra=spectra,uniform=uniform,shuffled={metric:float(np.mean([r[metric] for r in shuffled])) for metric in ['top1','mrr25']},generation_audit=audit)
        results.append(result)
        if i%10==0:print('Generated and ranked',i+1,'of',len(pairs),flush=True)
    save('per_query.json',results);save('candidates.json',candidates)
    metrics=summary(results);save('status.json',dict(status='COMPLETE',seconds=time.monotonic()-start,pairs=len(pairs),gpu=False))
    print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
