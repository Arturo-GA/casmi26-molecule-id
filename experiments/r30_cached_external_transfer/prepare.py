"""Label-free packing of fixed R10 candidates; known CE remains unknown."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *
sys.path.insert(0,str(R29/'upload'))
from chemistry_runtime import candidate,clean
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

def hits(ions,query):
    right=np.minimum(np.searchsorted(ions,query),len(ions)-1);left=np.maximum(0,right-1)
    chosen=np.where(abs(ions[left]-query)<=abs(ions[right]-query),left,right)
    keep=abs(ions[chosen]-query)<=np.maximum(.005,5e-6*np.maximum(query,ions[chosen]));hit=np.zeros(len(ions),np.float64);hit[chosen[keep]]=1;return hit

def main():
    start=time.monotonic();assert read(R29/'checks/numerical_audit.json')['status']=='PASS_ALL_NUMERICAL_SCORES'
    assert read(R28/'checks/development_audit.json')['status']=='PASS_COMPLETE_DEVELOPMENT_AUDIT'
    original=read(R10/'upload/launch_manifest.json');assert sha(R10/'upload/queries.parquet')==original['files']['queries.parquet']
    integrity=read(R10/'output/r10_baseline_integrity.json');base=pd.read_csv(R10/'output/r10_baseline_0479.csv',dtype=str,keep_default_na=False)
    assert sha(R10/'output/r10_baseline_0479.csv')==integrity['baseline_sha256'];assert len(base)==512 and base.molecule_id.is_unique
    q=pd.read_parquet(R10/'upload/queries.parquet');assert len(q)==875 and all(len(x)==0 for x in q.collision_energy_ev)
    positive=q[q.adduct=='[M+H]+'];assert positive.molecule_id.nunique()==414
    queries={mid:[clean(r.ms2_mzs,r.ms2_normalized_intensities,r.precursor_mz) for r in g.itertuples()] for mid,g in positive.groupby('molecule_id')}
    inputs=HERE/'inputs';inputs.mkdir(parents=True,exist_ok=True)
    rows=[];mf=[];fr=[];ds=[];weights=[];shuffled=[];offsets=[0];dense=0;theory_truncated=0;cache={};support_count=0
    for qi,row in enumerate(base.itertuples(index=False)):
        observed=queries.get(row.molecule_id,[])
        for rank,smiles in enumerate(row.smiles.split(';'),1):
            item=dict(molecule_id=row.molecule_id,smiles=smiles,baseline_rank=rank,query_supported=bool(observed),feature_index=None,formula=None,supported=False,reason='query_without_MplusH')
            if observed:
                if smiles not in cache:cache[smiles]=candidate(smiles)
                f=cache[smiles];m=Chem.MolFromSmiles(smiles);item.update(formula=rdMolDescriptors.CalcMolFormula(m) if m is not None else None,supported=bool(f['supported']),reason=f.get('reason'))
                if f['supported']:
                    ion=f['mass'];w=np.zeros(len(ion),np.float64)
                    for x in observed:
                        hit=hits(ion,x)
                        if support_count%47==0:
                            distance=abs(x[:,None]-ion[None,:]);near=distance.argmin(1);ok=distance[np.arange(len(x)),near]<=np.maximum(.005,5e-6*np.maximum(x,ion[near]));expected=np.zeros(len(ion));expected[np.unique(near[ok])]=1
                            np.testing.assert_array_equal(hit,expected);dense+=1
                        w+=hit/np.sqrt(max(1,len(x)))/len(observed)
                    shuffled_w=np.stack([w[np.random.default_rng(seed('R30SHUFFLE:'+smiles+':'+str(e))).permutation(len(w))] for e in [20,40,60]],axis=1)
                    assert all(np.array_equal(np.sort(shuffled_w[:,e]),np.sort(w)) for e in range(3))
                    item.update(feature_index=support_count,retained_ions=len(ion),theoretical_ions=f['theoretical_ions'],spectra=len(observed),energy_policy='uniform_marginalization_20_40_60_not_observed')
                    mf.append(f['molecular_fp']);fr.append(f['ion_fp']);ds.append(f['descriptors']);weights.append(w.astype(np.float32));shuffled.append(shuffled_w.astype(np.float32));offsets.append(offsets[-1]+len(ion));support_count+=1
                    theory_truncated+=f['theoretical_ions']>len(ion)
            rows.append(item)
        if qi%50==0:print(json.dumps(dict(prepared_queries=qi+1,ions=offsets[-1],seconds=round(time.monotonic()-start,1))),flush=True)
        assert time.monotonic()-start<1800,'Preparation budget exceeded'
    arrays=dict(molecule_fp=np.stack(mf),ion_fp=np.concatenate(fr),descriptors=np.concatenate(ds),weights=np.concatenate(weights),shuffled_weights=np.concatenate(shuffled),offsets=np.array(offsets,np.int64))
    for name,a in arrays.items():np.save(inputs/f'{name}.npy',a,allow_pickle=False)
    save(inputs/'candidates.json',rows)
    source_paths=[HERE/'PROTOCOL.txt',R10/'output/r10_baseline_0479.csv',R10/'upload/queries.parquet',R10/'output/r10_baseline_integrity.json',R29/'upload/chemistry_runtime.py',R29/'upload/graph_fragments.py',R29/'upload/runtime_common.py',R29/'upload/fusion.py']
    models=[]
    for folder,prefix in [(R28,'r28'),(R27,'r27')]:
        for rec in read(folder/'training_result.json')['models']:
            if prefix=='r27' and rec['kind']!='full':continue
            path=folder/rec['path'];assert sha(path)==rec['sha256'];models.append(dict(name=f"{prefix}_{rec['kind']}_{rec['seed']}",kind=rec['kind'],seed=rec['seed'],path=str(path),sha256=rec['sha256']))
    report=dict(status='PREPARED_LABEL_FREE',utc=utc(),seconds=time.monotonic()-start,queries=512,compatible_queries=414,unchanged_query_fallback=98,
        candidates=len(rows),supported_pairs=support_count,ions=offsets[-1],truncated_pairs=theory_truncated,independent_dense_matches=dense,models=models,
        sources={str(p):sha(p) for p in source_paths},files={p.name:sha(p) for p in inputs.iterdir() if p.is_file()},
        original_baseline_integrity_status=integrity['status'],confirmation_reserved_read=False,labels_read=False,code_sha256=sha(Path(__file__)))
    save(HERE/'prepared_manifest.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ['sources','files','models']},indent=2),flush=True)

if __name__=='__main__':main()
