"""E3 CPU pilot: paired spectra, same identity/adduct/instrument/library.
Strict measured individual eV only. No simulation or bond-localization claim.
Frozen E1 structure splits, ridge models; alpha selected on validation only.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[name]='1'
import hashlib,json,time
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
E1=ROOT/'experiments/patterns_pilot/run_v3'
OUT=Path(__file__).parent/'results'
OUT.mkdir(parents=True,exist_ok=True)
SEED=20261004
def stable(s):return int.from_bytes(hashlib.sha256(str(s).encode()).digest()[:8],'big')
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def scalar_energy(values,unit):
    if str(unit).strip().lower()!='ev' or values is None:return None
    try:a=np.asarray(values,dtype=float).reshape(-1)
    except (TypeError,ValueError):return None
    if len(a)!=1 or not np.isfinite(a[0]) or a[0]<0:return None
    return float(a[0])
def featurize(mz,it,prec):
    mz=np.asarray(mz,dtype=float);it=np.asarray(it,dtype=float)
    ok=np.isfinite(mz)&np.isfinite(it)&(it>0)&(mz>=0)&(mz<=prec+2)
    mz=mz[ok];it=it[ok]
    out=np.zeros(3000,np.float32)
    if not len(mz):return out
    w=np.sqrt(it/it.max())
    for v,off in [(mz,0),(prec-mz,1500)]:
        mask=(v>=0)&(v<1500);np.maximum.at(out,v[mask].astype(int)+off,w[mask])
    return out/max(float(np.linalg.norm(out)),1e-8)
def representation(low,high,meta,mode,flips):
    mean=(low+high)/2;delta=high-low
    if mode=='collapsed':delta=np.zeros_like(delta)
    elif mode=='unordered':delta=np.abs(delta)
    elif mode=='shuffled':delta=delta*flips[:,None]
    elif mode!='ordered':raise ValueError(mode)
    return np.concatenate([mean,delta,meta],axis=1).astype(np.float64)
def main():
    start=time.monotonic()
    import pyarrow.parquet as pq
    from rdkit import Chem,RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from sklearn.metrics import average_precision_score
    import rdkit
    assert rdkit.__version__=='2026.03.3';RDLogger.DisableLog('rdApp.*')
    with np.load(E1/'prepared_data.npz') as z:d={k:z[k] for k in z.files if k!='inputs'}
    keys=d['keys'].tolist();idx={k:i for i,k in enumerate(keys)}
    splits={keys[int(i)]:s for s in ['train','validation','evaluation','np_eval'] for i in d[s]}
    pair_cache=OUT/'pairs.npz'
    if not pair_cache.exists():
        cols=['inchikey14','normalized_smiles','ingest_lib','adduct','ionization_mode',
              'instrument_type','collision_energy_ev','collision_energy_orig_units','precursor_mz']
        print('Reading metadata',flush=True)
        meta=pq.read_table(ROOT/'data/train.parquet',columns=cols).to_pandas()
        mapping_path=OUT/'identity_mapping.json'
        if mapping_path.exists():mapping=json.loads(mapping_path.read_text())
        else:
            selected=set(meta.loc[meta.ingest_lib.eq('enveda-np-examples'),'inchikey14'])
            for src,g in meta.groupby('ingest_lib'):
                selected.update(sorted(set(g.inchikey14.dropna()),key=stable)[:4000 if src=='enveda-180' else 1000])
            reps=meta[meta.inchikey14.isin(selected)].drop_duplicates('inchikey14')
            can=rdMolStandardize.TautomerEnumerator();mapping={}
            for n,r in enumerate(reps.itertuples()):
                m=Chem.MolFromSmiles(r.normalized_smiles)
                if m is None:continue
                Chem.RemoveStereochemistry(m);m=can.Canonicalize(m)
                key=Chem.MolToInchiKey(m).split('-')[0]
                if key in idx:mapping[r.inchikey14]=key
                if n%2000==0:print('Identity map',n,flush=True)
            save('identity_mapping.json',mapping)
        groups=defaultdict(dict);rejected=defaultdict(int)
        for r in meta[meta.inchikey14.isin(mapping)].itertuples():
            k=mapping[r.inchikey14]
            if splits[k]=='np_eval' and r.ingest_lib!='enveda-np-examples':continue
            e=scalar_energy(r.collision_energy_ev,r.collision_energy_orig_units)
            if e is None:rejected['not_single_measured_ev']+=1;continue
            if not isinstance(r.instrument_type,str) or not r.instrument_type.strip():
                rejected['missing_instrument']+=1;continue
            if not isinstance(r.adduct,str) or not np.isfinite(r.precursor_mz):continue
            g=(k,str(r.adduct),str(r.ionization_mode),r.instrument_type,str(r.ingest_lib))
            groups[g].setdefault(e,(int(r.Index),float(r.precursor_mz)))
        best={}
        for g,energies in groups.items():
            low=min(energies);high=max(energies)
            if high-low<10:continue
            if abs(energies[low][1]-energies[high][1])>max(0.01,energies[low][1]*20e-6):continue
            record=dict(key=g[0],adduct=g[1],mode=g[2],instrument=g[3],source=g[4],
                        low=low,high=high,low_row=energies[low][0],high_row=energies[high][0])
            # Deterministic choice uses metadata only, never labels or model scores.
            order=(high-low,g[4]=='enveda-180',str(g))
            if g[0] not in best or order>best[g[0]][0]:best[g[0]]=(order,record)
        records=[best[k][1] for k in sorted(best)]
        print('Comparable molecules',len(records),flush=True)
        wanted={r[side+'_row']:(i,j) for i,r in enumerate(records) for j,side in enumerate(['low','high'])}
        x=np.zeros((len(records),2,3000),np.float32)
        offset=0
        for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=8192,
                            columns=['ms2_mzs','ms2_normalized_intensities','precursor_mz']):
            ids=[r for r in wanted if offset<=r<offset+batch.num_rows]
            if ids:
                sub=batch.take(np.array(ids)-offset).to_pandas()
                for row,rid in zip(sub.itertuples(index=False),ids):
                    i,j=wanted[rid];x[i,j]=featurize(row.ms2_mzs,row.ms2_normalized_intensities,row.precursor_mz)
            offset+=batch.num_rows
        good=np.linalg.norm(x,axis=2).min(axis=1)>0
        x=x[good];records=[r for r,ok in zip(records,good) if ok]
        save('pair_manifest.json',records)
        np.savez_compressed(pair_cache,spectra=x,keys=np.array([r['key'] for r in records]))
        save('audit.json',dict(pairs=len(records),excluded=dict(rejected),
            panels={s:sum(splits[r['key']]==s for r in records) for s in ['train','validation','evaluation','np_eval']},
            sources={s:sum(r['source']==s for r in records) for s in sorted(set(r['source'] for r in records))},
            rule='same identity/adduct/polarity/instrument/source; two individual measured eV values; gap>=10 eV',
            information='independent acquisitions, not a time-resolved fragmentation trajectory'))
    z=np.load(pair_cache);x=z['spectra'];ks=z['keys'].tolist()
    records=json.loads((OUT/'pair_manifest.json').read_text())
    y=d['targets'][[idx[k] for k in ks],:12].astype(np.float64)
    panels={s:np.array([i for i,k in enumerate(ks) if splits[k]==s],dtype=int) for s in ['train','validation','evaluation','np_eval']}
    assert len(panels['train'])>=100 and len(panels['validation'])>=20
    # Fixed label-independent random projection controls compute and capacity.
    rng=np.random.default_rng(SEED)
    proj=rng.choice([-1.,1.],size=(3000,128)).astype(np.float32)/np.sqrt(128)
    low=x[:,0]@proj;high=x[:,1]@proj
    metadata=np.array([[r['low']/100,r['high']/100,r['mode']=='negative'] for r in records])
    # Independent namespace: the E1 split also uses stable(key)%10. Reusing
    # its parity would make all validation signs negative and evaluation positive.
    flips=np.array([1 if stable('energy_flip:'+k)%2 else -1 for k in ks])
    tr=panels['train'];va=panels['validation'];preds={};selection={};scores={}
    for mode in ['collapsed','unordered','ordered','shuffled']:
        features=representation(low,high,metadata,mode,flips)
        mean=features[tr].mean(axis=0);sd=features[tr].std(axis=0);sd[sd<1e-6]=1
        f=(features-mean)/sd
        ym=y[tr].mean(axis=0)
        gram=f[tr].T@f[tr];rhs=f[tr].T@(y[tr]-ym)
        best=None;curve=[]
        for alpha in [1.,10.,100.,1000.]:
            w=np.linalg.solve(gram+alpha*np.eye(f.shape[1]),rhs)
            p=np.clip(f@w+ym,1e-5,1-1e-5)
            loss=float(-(y[va]*np.log(p[va])+(1-y[va])*np.log1p(-p[va])).mean())
            curve.append(dict(alpha=alpha,validation_bce=loss))
            if best is None or loss<best[0]:best=(loss,alpha,p,w)
        preds[mode]=best[2];selection[mode]=dict(alpha=best[1],curve=curve)
        np.savez_compressed(OUT/(mode+'_model.npz'),weights=best[3],input_mean=mean,input_std=sd,target_mean=ym,projection=proj)
        scores[mode]={}
        for s,ids in panels.items():
            if s=='train' or not len(ids):continue
            valid=[j for j in range(12) if 0<y[ids,j].sum()<len(ids)]
            bce=-(y[ids]*np.log(best[2][ids])+(1-y[ids])*np.log1p(-best[2][ids]))
            scores[mode][s]=dict(n=len(ids),bce=float(bce.mean()),
                macro_ap=float(np.mean([average_precision_score(y[ids,j],best[2][ids,j]) for j in valid])) if valid else None)
    comparisons={}
    for panel in ['evaluation','np_eval']:
        ids=panels[panel]
        if not len(ids):continue
        comparisons[panel]={}
        for a,b in [('ordered','collapsed'),('ordered','unordered'),('ordered','shuffled')]:
            def loss(p):return -(y[ids]*np.log(p[ids])+(1-y[ids])*np.log1p(-p[ids])).mean(axis=1)
            delta=loss(preds[b])-loss(preds[a]);rng=np.random.default_rng(SEED)
            boot=[float(rng.choice(delta,len(delta),replace=True).mean()) for _ in range(2000)]
            comparisons[panel][a+'_vs_'+b]=dict(bce_improvement=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())
    save('metrics.json',scores);save('selection.json',selection);save('comparisons.json',comparisons)
    np.savez_compressed(OUT/'predictions.npz',keys=np.array(ks),truth=y,**preds)
    save('status.json',dict(status='COMPLETE',elapsed_seconds=time.monotonic()-start,device='CPU',kaggle_runs=0,
        limitations=['ridge pilot with 128-dimensional random projection and 1 Da bins',
        'only paired spectra in measured eV; subset not representative of all test molecules',
        'one group per molecule; grouping metadata does not prove identical acquisition settings',
        'E1 structure split, not scaffold-disjoint; no bond annotations or isomer ranking in E3',
        'unordered means abs difference in projected space, not a universal permutation-invariant model']))
    print(json.dumps(dict(metrics=scores,comparisons=comparisons)),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        save('status.json',dict(status='FAILED',error=str(e)));raise
