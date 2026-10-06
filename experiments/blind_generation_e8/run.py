"""E8: actual precursor-derived mass, blind analogs, generated-only ranking."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for v in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[v]='1'
import sys,json,time,math,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import Descriptors
ROOT=Path(__file__).resolve().parents[2]
E6=ROOT/'experiments/blind_analog_retrieval/results'
E1=ROOT/'experiments/patterns_pilot/run_v3'
E7=ROOT/'submissions/small_group_e7'
sys.path.insert(0,str(E7))
import kernel as e7
OUT=Path(__file__).parent/'results';OUT.mkdir(exist_ok=True)
def save(n,x):
    tmp=OUT/(n+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(OUT/n)
def prepare_masses(query_keys,info):
    mapping=json.loads((ROOT/'experiments/energy_pairs/results/identity_mapping.json').read_text())
    mapping={raw:key for raw,key in mapping.items() if key in set(query_keys)}
    wanted=pa.array(list(mapping));records={k:[] for k in query_keys};offset=0
    columns=['inchikey14','ms2_mzs','ms2_normalized_intensities','precursor_mz','adduct','ingest_lib']
    for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=8192,columns=columns,use_threads=False):
        ids=np.flatnonzero(pc.is_in(batch.column(0),value_set=wanted).to_numpy(zero_copy_only=False))
        for relative,r in zip(ids,batch.take(ids).to_pylist()):
            k=mapping[r['inchikey14']]
            if len(records[k])>=3 or (info[k]['split']=='np_eval' and r['ingest_lib']!='enveda-np-examples'):continue
            mz=np.asarray(r['ms2_mzs'],float);it=np.asarray(r['ms2_normalized_intensities'],float)
            valid=np.isfinite(mz)&np.isfinite(it)&(it>0)&(mz>=0)
            if not np.any(valid) or r['precursor_mz'] is None or not np.isfinite(r['precursor_mz']):continue
            records[k].append(dict(row=int(offset+relative),precursor=float(r['precursor_mz']),adduct=r['adduct'],source=r['ingest_lib']))
        offset+=batch.num_rows
    with np.load(E1/'prepared_data.npz') as z:
        original={str(k):float(v) for k,v in zip(z['keys'],z['inputs'][:,3000])}
    masses={}
    for k,rs in records.items():
        assert rs,k
        observed=np.array([r['precursor'] for r in rs]);adducts=np.array([r['adduct'] for r in rs],object)
        assert abs(observed.mean()/1500-original[k])<1e-6,(k,observed,original[k])
        neutral=e7.neutral_mass(observed,adducts);valid=np.isfinite(neutral)
        mass=float(np.median(neutral[valid])) if valid.any() else float(np.median(observed)-e7.PROTON)
        masses[k]=dict(mass=mass,recognized=int(valid.sum()),fallback=not bool(valid.any()),rows=rs)
    save('observed_masses.json',masses);print('Masses aligned to E1 spectra',len(masses),flush=True);return masses
class CachedGenerator(e7.SmallGroupGenerator):
    """Same chemistry; disk cache avoids recomputing cores for repeated references."""
    def __init__(self,groups):super().__init__(groups);self.core_cache={}
    def cores(self,smiles):
        if smiles not in self.core_cache:self.core_cache[smiles]=super().cores(smiles)
        return self.core_cache[smiles]
def predict(target_mass,analog_indices,analog_scores,reference_smiles,generator):
    products={}
    for idx,sim in zip(analog_indices[:25],analog_scores[:25]):
        if sim<=0:continue
        ref=reference_smiles[int(idx)];fp=generator.fingerprint(ref)
        if fp is None:continue
        for smi in generator.generate(ref,target_mass):
            candidate_fp=generator.fingerprint(smi)
            value=float(sim)**3*DataStructs.TanimotoSimilarity(fp,candidate_fp)
            products[smi]=max(value,products.get(smi,0.))
        if len(products)>=2000:
            products=dict(sorted(products.items(),key=lambda kv:(-kv[1],kv[0]))[:2000]);break
    identities={}
    # Match the shipped E7 resource bound. Chemistry canonicalization can be
    # expensive for tautomer-rich molecules; never normalize all 2000 products.
    for smi,score in sorted(products.items(),key=lambda kv:(-kv[1],kv[0]))[:100]:
        key,canonical=generator.identity(smi)
        if not key:continue
        # Canonicalization must preserve the same observed-mass constraint.
        mass=Descriptors.ExactMolWt(Chem.MolFromSmiles(canonical))
        if abs(mass-target_mass)>target_mass*10e-6:continue
        if key not in identities or score>identities[key]['score']:
            identities[key]=dict(key=key,smiles=canonical,score=score)
    return sorted(identities.values(),key=lambda r:(-r['score'],r['key']))
def evaluate(pool,truth):
    n=len(pool);keys=[r['key'] for r in pool]
    if truth not in keys:return dict(candidates=n,truth_generated=False,top1=0.,top25=0.,mrr25=0.,uniform_top1=0.,uniform_mrr25=0.)
    scores=np.round(np.array([r['score'] for r in pool]),12);score=scores[keys.index(truth)]
    above=int(np.sum(scores>score));tied=int(np.sum(scores==score));ranks=np.arange(above+1,above+tied+1,dtype=float)
    return dict(candidates=n,truth_generated=True,top1=float(above==0)/tied,top25=float(np.mean(ranks<=25)),mrr25=float(np.where(ranks<=25,1/ranks,0).mean()),uniform_top1=1/n,uniform_mrr25=float(np.sum(1/np.arange(1,min(n,25)+1))/n))
def summarize(rows,labels):
    metrics={}
    for panel in ['validation','evaluation','np_eval']:
        rs=[r for r in rows if r['split']==panel];n=len(rs);report=dict(n=n);metrics[panel]=report
        report['mass_within_10ppm']=sum(abs(r['mass_error_ppm'])<=10 for r in rs)
        report['mass_fallback']=sum(r['mass_fallback'] for r in rs)
        for arm in ['joint','mz']:
            report[arm]=dict(generated_truth=sum(r[arm]['truth_generated'] for r in rs),no_candidates=sum(r[arm]['candidates']==0 for r in rs),median_candidates=float(np.median([r[arm]['candidates'] for r in rs])),max_candidates=max(r[arm]['candidates'] for r in rs))
            for metric in ['top1','top25','mrr25','uniform_top1','uniform_mrr25']:
                report[arm][metric]=float(np.mean([r[arm][metric] for r in rs]))
        parent=list(range(n));seen={}
        def find(i):
            while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
            return i
        lookup={k:p for k,p in zip(labels['query_keys'],labels['positives'])}
        for i,r in enumerate(rs):
            for ref in lookup[r['query']]:
                if ref in seen:parent[find(i)]=find(seen[ref])
                else:seen[ref]=i
        grouped=defaultdict(list)
        for i,r in enumerate(rs):grouped[find(i)].append(r)
        groups=list(grouped.values());report['components']=len(groups)
        rng=np.random.default_rng(20261004);sums=np.array([sum(r['joint']['mrr25']-r['mz']['mrr25'] for r in g) for g in groups]);counts=np.array([len(g) for g in groups]);draws=[]
        for _ in range(2000):
            ids=rng.integers(len(groups),size=len(groups));draws.append(sums[ids].sum()/counts[ids].sum())
        report['joint_minus_mz_mrr25']=dict(delta=float(sums.sum()/counts.sum()),ci95=np.quantile(draws,[.025,.975]).tolist())
    save('metrics.json',metrics);return metrics
def main():
    import rdkit
    assert rdkit.__version__=='2026.03.3';RDLogger.DisableLog('rdApp.*');start=time.monotonic()
    save('status.json',dict(status='RUNNING',gpu=False))
    manifest=json.loads((E1/'split_manifest.json').read_text())['molecules'];info={r['key']:r for r in manifest}
    with np.load(E6/'retrieved_top100.npz') as z:d={k:z[k] for k in z.files}
    rk=d['reference_keys'].tolist();qk=d['query_keys'].tolist()
    assert not set(rk)&set(qk) and all(info[k]['split']=='train' for k in rk)
    reference_smiles=[info[k]['smiles'] for k in rk]
    mass_path=OUT/'observed_masses.json';masses=json.loads(mass_path.read_text()) if mass_path.exists() else prepare_masses(qk,info)
    generator=CachedGenerator(e7.SMALL_GROUP_CATALOG)
    core_path=OUT/'core_cache.json'
    if core_path.exists():generator.core_cache=json.loads(core_path.read_text())
    rows=[];pool_output=OUT/'predictions.jsonl'
    with pool_output.open('w',encoding='utf-8') as stream:
        for i,k in enumerate(qk):
            result=dict(query=k,split=info[k]['split'],observed_mass=masses[k]['mass'],mass_fallback=masses[k]['fallback'])
            for arm in ['joint','mz']:
                pool=predict(masses[k]['mass'],d[arm+'_indices'][i],d[arm+'_scores'][i],reference_smiles,generator)
                # Truth is consulted only AFTER all candidates and scores exist.
                result[arm]=evaluate(pool,k)
                stream.write(json.dumps(dict(query=k,arm=arm,candidates=pool[:25]))+'\n')
            true_mass=Descriptors.ExactMolWt(Chem.MolFromSmiles(info[k]['smiles']))
            result['mass_error_ppm']=(masses[k]['mass']-true_mass)/true_mass*1e6;rows.append(result)
            if i%25==0:
                print('Evaluated',i+1,'/',len(qk),'elapsed',round(time.monotonic()-start,1),'seconds',flush=True)
                save('per_query.partial.json',rows);save('core_cache.json',generator.core_cache)
    save('per_query.json',rows);save('core_cache.json',generator.core_cache)
    labels=json.loads((E6/'labels.json').read_text());metrics=summarize(rows,labels)
    save('status.json',dict(status='COMPLETE',seconds=time.monotonic()-start,queries=len(rows),gpu=False,canonicalize_top=100,e7_kernel_sha256=hashlib.sha256((E7/'kernel.py').read_bytes()).hexdigest()))
    print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
