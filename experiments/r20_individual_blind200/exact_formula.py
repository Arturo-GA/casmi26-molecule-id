"""Composition mass evidence: bounded atoms, explicit adduct, and shifted-mass nulls.
No identities/answers/groups, no learned parameters, and no connectivity claim.
"""
from common import *
from functools import lru_cache
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.*')
CFG=read(HERE/'technical_config.json')['exact_formula'];PT=Chem.GetPeriodicTable();HM=PT.GetMostCommonIsotopeMass('H');EM=CFG['electron_mass']
@lru_cache(maxsize=8192)
def composition(smi):
    m=Chem.MolFromSmiles(smi)
    if m is None or Chem.GetFormalCharge(m) or any(a.GetIsotope() for a in m.GetAtoms()):return None
    return tuple(sorted(collections.Counter(a.GetSymbol() for a in Chem.AddHs(m).GetAtoms()).items()))
@lru_cache(maxsize=32)
def heavy_table(comp,adduct):
    counts=dict(comp)
    if adduct=='[M+H]+':counts['H']=counts.get('H',0)+1
    elif adduct=='[M-H]-':counts['H']=counts.get('H',0)-1
    elif adduct=='[M+Na]+':counts['Na']=counts.get('Na',0)+1
    elif adduct=='[M+NH4]+':counts['H']=counts.get('H',0)+4;counts['N']=counts.get('N',0)+1
    else:return None,'unsupported_adduct'
    if counts.get('H',0)<0:return None,'negative_hydrogen'
    heavy=[(e,n) for e,n in sorted(counts.items()) if e!='H'];size=int(np.prod([n+1 for e,n in heavy],dtype=np.int64))
    if size>CFG['max_heavy_combinations']:return None,'composition_cap'
    masses=np.zeros(1,np.float64)
    for e,n in heavy:masses=(masses[:,None]+np.arange(n+1)*PT.GetMostCommonIsotopeMass(e)).reshape(-1)
    return (masses,counts.get('H',0),EM if adduct=='[M-H]-' else -EM),None
def similarity(mz,table):
    masses,nh,electron=table;best=np.zeros(len(mz));sigma=np.maximum(CFG['sigma_da'],np.asarray(mz)*CFG['sigma_ppm']*1e-6)
    # Chunked exact nearest-H solution: equivalent to exhaustive integer H search.
    for start in range(0,len(masses),16384):
        heavy=masses[start:start+16384,None];hh=np.clip(np.rint((mz[None,:]-electron-heavy)/HM),0,nh)
        delta=np.abs(heavy+hh*HM+electron-mz[None,:]);local=delta.min(0);best=np.maximum(best,np.exp(-.5*(local/sigma)**2))
    return best
def view_score(comp,adduct,mz,intensity):
    table,why=heavy_table(comp,adduct)
    if table is None:return None,why
    ix=np.argsort(-np.asarray(intensity),kind='stable')[:CFG['peaks_per_view']];x=np.asarray(mz)[ix];y=np.asarray(intensity)[ix];w=y/y.sum()
    real=similarity(x,table);null=sum(similarity(x+s,table) for s in CFG['null_shifts'])/len(CFG['null_shifts'])
    return float(np.clip(np.dot(w,real-null),0,1)),None
def score(smi,views):
    comp=composition(smi)
    if comp is None:return None,{'unsupported_composition':1}
    values=[];fail=collections.Counter()
    for row in views:
        x=np.asarray(row['ms2_mzs'],float);y=np.asarray(row['ms2_normalized_intensities'],float);keep=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<float(row['precursor_mz'])-1.5)&(y>0)
        assert keep.sum()>=5
        value,why=view_score(comp,row['adduct'],x[keep],y[keep])
        if why:fail[why]+=1
        else:values.append(value)
    return (float(np.mean(values)) if len(values)==len(views) else None),dict(fail)
def main():
    start=time.monotonic();chosen=read(HERE/'retrieval_choice.json')['chosen'];ret=read(HERE/'retrieval.json');groups=collections.defaultdict(list)
    for r in pq.read_table(HERE/'inputs/queries.parquet',use_threads=False).to_pylist():groups[r['molecule_id']].append(r)
    results={};fails=collections.Counter();nrows=0
    for j,(mid,item) in enumerate(ret.items()):
        smiles=sorted({c['smiles'] for name in {'R0',chosen} for c in item['policies'][name]['candidates']});scores={};cache={}
        for smi in smiles:
            comp=composition(smi)
            if comp not in cache:cache[comp]=score(smi,groups[mid])
            value,why=cache[comp];scores[smi]=dict(score=value,unavailable=why);fails.update(why);nrows+=1
        results[mid]=scores
        if (j+1)%25==0:print('EXACT',j+1,'/200',round(time.monotonic()-start,1),'seconds',flush=True)
    save(HERE/'exact_scores.json',results)
    audit=dict(status='PASS',labels_read=False,queries=len(results),candidate_rows=nrows,unavailable_reasons=dict(fails),seconds=time.monotonic()-start,config_sha256=sha(HERE/'technical_config.json'),code_sha256=sha(Path(__file__)))
    save(HERE/'exact_audit.json',audit);print(json.dumps(audit))
if __name__=='__main__':main()
