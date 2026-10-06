"""E4b: expanded, held-out, rooted terminal-substitution benchmark, CPU only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for v in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[v]='1'
import sys,json,time,hashlib,importlib.util,argparse
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from rdkit import Chem,RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).parent/'results'
OUT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('e4_previous',ROOT/'experiments/modification_localization/run.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def save(n,x):
    temp=OUT/(n+'.tmp');temp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');temp.replace(OUT/n)
def stable(x):return int.from_bytes(hashlib.sha256(str(x).encode()).digest()[:8],'big')
def eligible(m):
    return m is not None and 3<=m.GetNumAtoms()<=80 and len(Chem.GetMolFrags(m))==1 and all(a.GetFormalCharge()==0 and a.GetAtomicNum()>1 for a in m.GetAtoms())
def signatures(m):
    """Root marks the attachment position, preventing positional false matches."""
    result=[]
    for a in m.GetAtoms():
        if a.GetDegree()!=1 or a.GetFormalCharge()!=0 or a.GetBonds()[0].GetBondType()!=Chem.BondType.SINGLE:continue
        rw=Chem.RWMol(m)
        for atom in rw.GetAtoms():atom.SetAtomMapNum(0)
        neighbor=a.GetNeighbors()[0].GetIdx();rw.GetAtomWithIdx(neighbor).SetAtomMapNum(1)
        rw.RemoveAtom(a.GetIdx())
        try:
            core=rw.GetMol();Chem.SanitizeMol(core)
            rooted=Chem.MolToSmiles(core)
            for atom in core.GetAtoms():atom.SetAtomMapNum(0)
            plain=Chem.MolToSmiles(core)
            result.append(dict(rooted=rooted,core=plain,site=a.GetIdx(),element=a.GetAtomicNum()))
        except Exception:pass
    return result
def heavy_signature(m):return tuple(sorted(Counter(a.GetAtomicNum() for a in m.GetAtoms()).items()))
def load_queries():
    manifest=json.loads((ROOT/'experiments/patterns_pilot/run_v3/split_manifest.json').read_text())['molecules']
    return {r['key']:r for r in manifest if r['split']!='train'}
def build_catalog():
    queries=load_queries();heldout=set(queries);querycores=defaultdict(list);heavycores=set()
    for k,r in queries.items():
        m=Chem.MolFromSmiles(r['smiles'])
        if not eligible(m):continue
        for s in signatures(m):
            querycores[s['rooted']].append(dict(query=k,query_site=s['site'],element=s['element']))
            cm=Chem.MolFromSmiles(s['core']);heavycores.add(heavy_signature(cm))
    print('Query identities',len(queries),'rooted cores',len(querycores),flush=True)
    raw=pq.read_table(ROOT/'data/train.parquet',columns=['inchikey14','normalized_smiles']).to_pandas().drop_duplicates()
    raw=raw.dropna().sort_values(['inchikey14','normalized_smiles'])
    print('Unique raw structures',len(raw),flush=True)
    canon=rdMolStandardize.TautomerEnumerator();references={};matches={};raw_to_ref={};stats=Counter()
    for ordinal,r in enumerate(raw.itertuples(index=False)):
        if ordinal%10000==0:print('Scanning',ordinal,'of',len(raw),'matched references',len(references),flush=True)
        m=Chem.MolFromSmiles(r.normalized_smiles);stats['raw_scanned']+=1
        if not eligible(m):continue
        Chem.RemoveStereochemistry(m)
        counts=Counter(a.GetAtomicNum() for a in m.GetAtoms())
        possible=False
        for a in m.GetAtoms():
            if a.GetDegree()!=1 or a.GetBonds()[0].GetBondType()!=Chem.BondType.SINGLE:continue
            c=counts.copy();c[a.GetAtomicNum()]-=1
            if tuple(sorted((k,v) for k,v in c.items() if v)) in heavycores:possible=True;break
        if not possible:continue
        ss=signatures(m)
        if not any(s['rooted'] in querycores for s in ss):continue
        m=canon.Canonicalize(m);k=Chem.MolToInchiKey(m).split('-')[0]
        if k in heldout:stats['heldout_references_excluded']+=1;continue
        # Atom ordering of canonical SMILES is the one saved and used for labels.
        smi=references[k]['smiles'] if k in references else Chem.MolToSmiles(m)
        m=Chem.MolFromSmiles(smi)
        accepted=[]
        for s in signatures(m):
            for q in querycores.get(s['rooted'],[]):
                if q['element']==s['element']:continue
                if abs(Descriptors.ExactMolWt(m)-Descriptors.ExactMolWt(Chem.MolFromSmiles(queries[q['query']]['smiles'])))<.02:continue
                accepted.append(dict(query=q['query'],query_site=q['query_site'],reference=k,site=s['site'],rooted=s['rooted'],core=s['core']))
        if accepted:
            references[k]=dict(key=k,smiles=smi)
            raw_to_ref[r.inchikey14]=k
            for match in accepted:matches[(match['query'],k,match['site'],match['query_site'])]=match
        if ordinal and ordinal%10000==0:print('Scanned',ordinal,'matched references',len(references),flush=True)
        if stats['raw_scanned']%25000==0:print('Progress raw',stats['raw_scanned'],flush=True)
    result=dict(queries=queries,references=references,matches=list(matches.values()),raw_to_ref=raw_to_ref,stats=dict(stats))
    save('catalog.json',result)
    print('Catalog:',len(references),'references;',len(matches),'structural matches;',len({r['query'] for r in matches.values()}),'queries',flush=True)
    return result
def energy(value,unit):
    if str(unit).strip().lower()!='ev' or value is None:return None
    try:a=np.asarray(value,float).reshape(-1)
    except (TypeError,ValueError):return None
    if len(a)!=1 or not np.isfinite(a[0]) or a[0]<0:return None
    return float(a[0])
def select_pairs(catalog):
    queries=catalog['queries'];references=catalog['references']
    mapping=json.loads((ROOT/'experiments/energy_pairs/results/identity_mapping.json').read_text())
    raw_query={k:v for k,v in mapping.items() if v in queries}
    raw_ref=catalog['raw_to_ref']
    assert not set(raw_query)&set(raw_ref)
    groups=defaultdict(dict);offset=0;stats=Counter()
    cols=['inchikey14','ingest_lib','adduct','ionization_mode','instrument_type','collision_energy_ev','collision_energy_orig_units','precursor_mz']
    import pyarrow.compute as pc
    wanted=list(set(raw_query)|set(raw_ref));wanted_array=__import__('pyarrow').array(wanted)
    for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=16384,columns=cols):
        keep=pc.is_in(batch.column(0),value_set=wanted_array).to_numpy(zero_copy_only=False)
        ids=np.flatnonzero(keep)
        for relative,r in zip(ids,batch.take(ids).to_pylist()):
            rawid=r['inchikey14'];k=raw_query.get(rawid,raw_ref.get(rawid));src=r['ingest_lib']
            if k in queries and queries[k]['split']=='np_eval' and src!='enveda-np-examples':continue
            e=energy(r['collision_energy_ev'],r['collision_energy_orig_units'])
            adduct=r['adduct'];mode=r['ionization_mode'];instrument=r['instrument_type'];prec=r['precursor_mz']
            if e is None or adduct not in ['[M+H]+','[M-H]-'] or not instrument or not src or mode not in ['positive','negative']:continue
            if (adduct=='[M+H]+')!=(mode=='positive') or prec is None or not np.isfinite(prec):continue
            condition=(adduct,mode,instrument,e,src)
            groups[k].setdefault(condition,dict(row=int(offset+relative),precursor=float(prec)))
            stats['eligible_rows']+=1
        offset+=batch.num_rows
    print('Spectral identities',len(groups),'eligible rows',stats['eligible_rows'],flush=True)
    candidates=defaultdict(list)
    for r in catalog['matches']:
        expected=Descriptors.ExactMolWt(Chem.MolFromSmiles(queries[r['query']]['smiles']))-Descriptors.ExactMolWt(Chem.MolFromSmiles(references[r['reference']]['smiles']))
        for qc,qrow in groups[r['query']].items():
            for rc,rrow in groups[r['reference']].items():
                if qc[:4]!=rc[:4]:continue
                if abs((qrow['precursor']-rrow['precursor'])-expected)>max(.01,qrow['precursor']*20e-6):stats['mass_mismatch']+=1;continue
                panel='strict' if qc[4]==rc[4] else 'cross_source'
                pair=dict(**r,panel=panel,split=queries[r['query']]['split'],query_row=qrow['row'],reference_row=rrow['row'],energy=qc[3],adduct=qc[0],mode=qc[1],instrument=qc[2],query_source=qc[4],reference_source=rc[4])
                candidates[(panel,r['query'])].append(pair)
    selected=[]
    for group,choices in sorted(candidates.items()):
        selected.append(min(choices,key=lambda r:(stable((r['reference'],r['site'],r['query_site'])), -r['energy'],r['query_row'],r['reference_row'])))
    save('pair_manifest.json',selected)
    save('selection_audit.json',dict(**stats,panels=dict(Counter(r['panel']+':'+r['split'] for r in selected)),structural_queries=len({r['query'] for r in catalog['matches']}),queries_with_spectra=sum(bool(groups[k]) for k in queries)))
    print('Selected panels',dict(Counter(r['panel']+':'+r['split'] for r in selected)),flush=True)
    return selected
def load_spectra(selected):
    wanted={r[v] for r in selected for v in ['query_row','reference_row']};raw={};offset=0
    for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=8192,columns=['ms2_mzs','ms2_normalized_intensities','precursor_mz']):
        ids=sorted(i for i in wanted if offset<=i<offset+batch.num_rows)
        if ids:
            for i,r in zip(ids,batch.take(np.array(ids)-offset).to_pylist()):raw[str(i)]=r
        offset+=batch.num_rows
    save('spectra.json',raw);return raw
def summarize(results):
    metrics={}
    for panel in ['strict','cross_source']:
        metrics[panel]={}
        for split in ['validation','evaluation','np_eval']:
            rs=[r for r in results if r['panel']==panel and r['split']==split]
            report=dict(n=len(rs));metrics[panel][split]=report
            if not rs:continue
            for name in ['top1','random_top1','shuffled_top1','terminal_top1','terminal_random_top1','terminal_shuffled_top1']:
                report[name]=float(np.mean([r[name] for r in rs]))
            report['annotated_shifted_queries']=sum(r['annotated_shifted']>0 for r in rs)
            report['no_annotations']=sum(r['annotated']==0 for r in rs)
            # Connected components: same core OR shared reference implies dependence.
            parent=list(range(len(rs)))
            def find(i):
                while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
                return i
            seen={}
            for i,r in enumerate(rs):
                for label in [('core',r['core']),('reference',r['reference'])]:
                    if label in seen:parent[find(i)]=find(seen[label])
                    else:seen[label]=i
            blocks=defaultdict(list)
            for i,r in enumerate(rs):blocks[find(i)].append(r)
            blocks=list(blocks.values());report['independent_components']=len(blocks)
            report['interpretation']='descriptive_only' if len(rs)<30 else 'pilot_not_power_validated'
            if len(blocks)<10:continue
            rng=np.random.default_rng(20261004)
            for actual,control in [('terminal_top1','terminal_random_top1'),('terminal_top1','terminal_shuffled_top1'),('top1','random_top1'),('top1','shuffled_top1')]:
                sums=np.array([sum(r[actual]-r[control] for r in b) for b in blocks]);counts=np.array([len(b) for b in blocks])
                draws=[]
                for _ in range(2000):
                    ids=rng.integers(len(blocks),size=len(blocks));draws.append(sums[ids].sum()/counts[ids].sum())
                report[actual+'_vs_'+control]=dict(delta=float(sums.sum()/counts.sum()),ci95=np.quantile(draws,[.025,.975]).tolist())
    save('metrics.json',metrics);return metrics
def evaluate(catalog,selected,raw):
    results=[]
    for index,r in enumerate(selected):
        m=Chem.MolFromSmiles(catalog['references'][r['reference']]['smiles'])
        a=raw[str(r['reference_row'])];b=raw[str(r['query_row'])]
        aa=old.clean(a['ms2_mzs'],a['ms2_normalized_intensities'],a['precursor_mz'])
        bb=old.clean(b['ms2_mzs'],b['ms2_normalized_intensities'],b['precursor_mz'])
        delta=b['precursor_mz']-a['precursor_mz']
        score,controls,audit=old.localize(m,aa,bb,delta,r['mode']=='positive',stable('E4bcontrol:'+r['query']+r['panel']))
        ranks=list(Chem.CanonicalRankAtoms(m,breakTies=False));truth={i for i,v in enumerate(ranks) if v==ranks[r['site']]}
        terminal=sorted({s['site'] for s in signatures(m)});terminal_truth={i for i,v in enumerate(terminal) if v in truth}
        assert terminal_truth and r['reference'] not in catalog['queries']
        result=dict(**r,**audit,true_sites=sorted(truth),terminal_candidates=len(terminal),heavy_atoms=m.GetNumAtoms(),top1=old.top1(score,truth),random_top1=len(truth)/m.GetNumAtoms(),shuffled_top1=float(np.mean([old.top1(s,truth) for s in controls])),terminal_top1=old.top1(score[terminal],terminal_truth),terminal_random_top1=len(terminal_truth)/len(terminal),terminal_shuffled_top1=float(np.mean([old.top1(s[terminal],terminal_truth) for s in controls])))
        results.append(result)
        if index%10==0:print('Evaluated',index+1,'of',len(selected),flush=True);save('per_query.partial.json',results)
    save('per_query.json',results);return summarize(results)
def main():
    import rdkit
    assert rdkit.__version__=='2026.03.3';RDLogger.DisableLog('rdApp.*')
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['catalog','select','evaluate','all'],default='all');args=p.parse_args()
    start=time.monotonic();save('status.json',dict(status='RUNNING',stage=args.stage,gpu=False))
    cpath=OUT/'catalog.json';catalog=json.loads(cpath.read_text()) if cpath.exists() else build_catalog()
    if args.stage=='catalog':return
    path=OUT/'pair_manifest.json';selected=json.loads(path.read_text()) if path.exists() else select_pairs(catalog)
    if args.stage=='select':return
    path=OUT/'spectra.json';raw=json.loads(path.read_text()) if path.exists() else load_spectra(selected)
    metrics=evaluate(catalog,selected,raw)
    save('status.json',dict(status='COMPLETE',seconds_this_invocation=time.monotonic()-start,gpu=False,pairs=len(selected)))
    print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
