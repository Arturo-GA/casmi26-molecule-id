"""Pack real full spectra and molecular graphs; reserve evaluation labels separately."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import *
import pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator,Descriptors,Lipinski,rdMolDescriptors,Crippen
from collections import defaultdict,Counter
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')

def canonical(mz,it):
    mz=np.asarray(mz,float);it=np.asarray(it,float)
    good=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(it>0);mz,it=mz[good],it[good]
    x,inv=np.unique(mz,return_inverse=True);y=np.bincount(inv,weights=it)
    return x,y/max(float(y.max()),1e-30) if len(y) else y

def descriptors(m):
    z=[a.GetAtomicNum() for a in m.GetAtoms()]
    return np.array([Descriptors.ExactMolWt(m)/1000,Crippen.MolLogP(m)/10,rdMolDescriptors.CalcTPSA(m)/300,
        Lipinski.NumHDonors(m)/10,Lipinski.NumHAcceptors(m)/20,Lipinski.NumRotatableBonds(m)/20,
        rdMolDescriptors.CalcNumRings(m)/10,rdMolDescriptors.CalcNumAromaticRings(m)/10,
        m.GetNumAtoms()/60,m.GetNumBonds()/75,sum(a.GetIsAromatic() for a in m.GetAtoms())/60,
        rdMolDescriptors.CalcFractionCSP3(m)]+[z.count(x)/60 for x in [6,7,8,9,15,16,17,35,53,5,14,34]],np.float32)

def main():
    start=time.monotonic();assert not (HERE/'prepared_manifest.json').exists()
    survey=read(HERE/'survey.json');assert survey['status']=='PASS_METADATA_CENSUS'
    for name,digest in survey['files'].items():assert sha(HERE/name)==digest
    allmeta={r['key']:r for r in read(HERE/'inputs/all_eligible_structures.json')}
    tasks=read(HERE/'inputs/tasks.json');hardkeys={r['key'] for r in tasks}
    pool=defaultdict(list)
    for k,r in allmeta.items():
        if r['role']=='fit':pool[r['formula']].append(k)
    warmkeys=sorted([k for k,r in allmeta.items() if r['role']=='fit' and k not in hardkeys and len(pool[r['formula']])>=2],key=h)[:8192]
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048);fps={}
    def fp(k):
        if k not in fps:fps[k]=gen.GetFingerprint(Chem.MolFromSmiles(allmeta[k]['smiles']))
        return fps[k]
    for k in warmkeys:
        others=[v for v in pool[allmeta[k]['formula']] if v!=k and allmeta[v]['identity_group']!=allmeta[k]['identity_group']]
        if not others:continue
        sims=DataStructs.BulkTanimotoSimilarity(fp(k),[fp(v) for v in others])
        rivals=sorted(zip(others,sims),key=lambda t:(-t[1],h(t[0])))[:8]
        tasks.append(dict(allmeta[k],rivals=[dict(key=v,tanimoto=float(t)) for v,t in rivals],warmup=True))
    tasks.sort(key=lambda t:(t['role'],h(t['key'])))
    for q in tasks:q['warmup']=bool(q.get('warmup',False))
    keys=sorted({q['key'] for q in tasks}|{v['key'] for q in tasks for v in q['rivals']},key=h);ki={k:i for i,k in enumerate(keys)}
    meta=pd.read_parquet(R27/'inputs/eligible_rows.parquet')
    rows=meta[meta.metric_key.isin({q['key'] for q in tasks})].copy();required=set(rows.row_id)
    # Same-condition Enveda record pairs from fit scaffolds only. No evaluation spectra.
    pairs=[p for p in read(ROOT/'experiments/r24_isomer_information/replicate_positive_pairs.json')
           if p['ingest_lib']=='enveda-180' and p['adduct']=='[M+H]+' and p['ce_key'] in [20,40,60]
           and p['key'] in allmeta and allmeta[p['key']]['role']=='fit']
    pairs=sorted(pairs,key=lambda p:h(str(p['rows'])))[:1000]
    for p in pairs:required.update(p['rows'])
    save(HERE/'selection_freeze.json',dict(utc=utc(),survey_sha256=sha(HERE/'survey.json'),prepare_sha256=sha(Path(__file__)),
        queries=len(tasks),hard_queries=sum(not q['warmup'] for q in tasks),warmup_queries=sum(q['warmup'] for q in tasks),
        candidate_structures=len(keys),replicate_conditions=len(pairs),raw_row_ids=sorted(required),confirmation_reserved_read=False))
    observed={};off=0;original_count=0
    for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=32768,columns=['ms2_mzs','ms2_normalized_intensities'],use_threads=False):
        take=[i for i in range(len(batch)) if off+i in required]
        if take:
            d=batch.take(pa.array(take)).to_pydict()
            for i,mz,it in zip(take,d['ms2_mzs'],d['ms2_normalized_intensities']):
                observed[off+i]=canonical(mz,it);original_count+=len(mz)
        off+=len(batch)
    assert set(observed)==required
    print('SPECTRA',len(observed),'seconds',round(time.monotonic()-start,1),flush=True)
    # Estimate conservative augmentation scale only from actual fit repetitions.
    ppm=[];dlog=[];missing=[];used=[]
    for p in pairs:
        x,a=observed[p['rows'][0]];y,b=observed[p['rows'][1]]
        if np.array_equal(x,y) and np.allclose(a,b,rtol=0,atol=1e-6):continue
        if not len(x) or not len(y):continue
        distance=abs(x[:,None]-y[None,:]);j=distance.argmin(1);ok=distance[np.arange(len(x)),j]<=np.maximum(.005,5e-6*np.maximum(x,y[j]))
        if ok.sum()<5:continue
        ppm.extend(((x[ok]-y[j[ok]])/x[ok]*1e6).tolist())
        dif=np.log(np.maximum(a[ok],1e-12))-np.log(np.maximum(b[j[ok]],1e-12));dlog.extend((dif-np.median(dif)).tolist())
        missing.append(1-.5*(ok.mean()+len(set(j[ok]))/len(y)));used.append(p)
    sufficient=len(used)>=50 and len({p['key'] for p in used})>=20
    aug=dict(status='EMPIRICAL_FIT_REPLICATES' if sufficient else 'INSUFFICIENT_REPLICATES_NO_STOCHASTIC_AUGMENTATION',
        conditions=len(used),identities=len({p['key'] for p in used}),
        ppm_sigma=float(min(2.,1.4826*np.median(np.abs(np.array(ppm)-np.median(ppm)))/np.sqrt(2))) if sufficient else 0.,
        log_intensity_sigma=float(min(.30,1.4826*np.median(np.abs(dlog))/np.sqrt(2))) if sufficient else 0.,
        weak_peak_drop=float(min(.05,np.median(missing))) if sufficient else 0.,
        limits='sigma<=2ppm,log_sigma<=0.30,drop<=0.05onlyintensity<0.1; train only',rows=[p['rows'] for p in used])
    save(HERE/'augmentation.json',aug)
    # Preserve every positive finite measured peak; merge only exactly identical masses.
    spectra=[];so=[0];query_meta=[];byrow=rows.set_index('row_id');qlookup={}
    lookup={(r.metric_key,int(r.ce_key)):r for r in rows.itertuples()}
    for qi,q in enumerate(tasks):
        qlookup[q['key']]=qi;view_counts=[];row_ids=[]
        for e in [20,40,60]:
            r=lookup[q['key'],e];mz,it=observed[r.row_id];assert len(mz)>0
            x=np.column_stack([mz,it,np.full(len(mz),e),np.full(len(mz),float(r.precursor_mz))]).astype(np.float32)
            spectra.append(x);view_counts.append(len(mz));row_ids.append(int(r.row_id))
        so.append(so[-1]+sum(view_counts));query_meta.append(dict(query_index=qi,role=q['role'],warmup=q['warmup'],peaks=view_counts,row_ids=row_ids))
    inp=HERE/'inputs';np.save(inp/'spectra.npy',np.concatenate(spectra));np.save(inp/'spectrum_offsets.npy',np.array(so,np.int64))
    # Fixed bins are used by the linear control only; learned branch uses all peaks.
    histogram=np.zeros((len(tasks),6144),np.float32);sp=np.load(inp/'spectra.npy',mmap_mode='r')
    for qi in range(len(tasks)):
        a,b=so[qi:qi+2];x=sp[a:b];e=(x[:,2]/20-1).astype(int)
        for loss in [False,True]:
            mass=np.maximum(0,x[:,3]-x[:,0]) if loss else x[:,0]
            bins=np.clip(mass.astype(int),0,1023)+1024*e+(3072 if loss else 0)
            histogram[qi]=histogram[qi]+np.bincount(bins,weights=np.sqrt(x[:,1]),minlength=6144)
        histogram[qi]/=max(float(np.linalg.norm(histogram[qi])),1e-12)
    np.save(inp/'histograms.npy',histogram)
    atoms=np.zeros((len(keys),60,9),np.float32);numbers=np.zeros((len(keys),60),np.int16);bonds=np.zeros((len(keys),60,60),np.uint8)
    mask=np.zeros((len(keys),60),bool);desc=[];packed=[];records=[]
    morgan=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024)
    for i,k in enumerate(keys):
        m=Chem.MolFromSmiles(allmeta[k]['smiles']);mask[i,:m.GetNumAtoms()]=True;desc.append(descriptors(m));fpv=np.zeros(1024,np.uint8)
        DataStructs.ConvertToNumpyArray(morgan.GetFingerprint(m),fpv);packed.append(np.packbits(fpv))
        for a in m.GetAtoms():
            j=a.GetIdx();numbers[i,j]=a.GetAtomicNum()
            atoms[i,j]=[a.GetMass()/200,a.GetTotalDegree()/6,a.GetTotalNumHs()/4,a.GetFormalCharge()/4,float(a.GetIsAromatic()),float(a.IsInRing()),int(a.GetHybridization())/8,a.GetIsotope()/200,a.GetAtomicNum()/100]
        for b in m.GetBonds():
            kind=4 if b.GetIsAromatic() else int(b.GetBondTypeAsDouble());assert kind in [1,2,3,4]
            bonds[i,b.GetBeginAtomIdx(),b.GetEndAtomIdx()]=kind;bonds[i,b.GetEndAtomIdx(),b.GetBeginAtomIdx()]=kind
        records.append(dict(allmeta[k],molecule_index=i))
    for name,value in dict(atoms=atoms,numbers=numbers,bonds=bonds,atom_mask=mask,descriptors=np.stack(desc),fingerprints=np.stack(packed)).items():np.save(inp/f'{name}.npy',value,allow_pickle=False)
    arrays={role:dict(query=[],candidates=[],gold=[],molecule=[],hard=[]) for role in ['fit','validation','evaluation']};answers=[]
    for qi,q in enumerate(tasks):
        ordered=sorted([q['key'],*[v['key'] for v in q['rivals']]],key=lambda k:h(q['key']+':order:'+k));ids=[ki[k] for k in ordered]
        a=arrays[q['role']];a['query'].append(qi);a['candidates'].append(ids+[-1]*(9-len(ids)));a['gold'].append(ordered.index(q['key']));a['molecule'].append(ki[q['key']]);a['hard'].append(not q['warmup'])
        if q['role']=='evaluation':answers.append(dict(query_index=qi,key=q['key'],smiles=q['smiles'],formula=q['formula'],scaffold=q['scaffold'],gold=ordered.index(q['key']),candidate_keys=ordered))
    for role,v in arrays.items():
        if role=='evaluation':v={k:z for k,z in v.items() if k not in ['gold','molecule']}
        np.savez_compressed(inp/f'{role}.npz',**{k:np.array(z,dtype=bool if k=='hard' else np.int64) for k,z in v.items()})
    save(HERE/'evaluation_answers.json',answers);save(inp/'query_metadata.json',query_meta);save(inp/'molecules.json',records)
    summary=dict(queries=len(tasks),roles={r:len(v['query']) for r,v in arrays.items()},hard_fit=1782,warmup_fit=sum(q['warmup'] for q in tasks),
        structures=len(keys),spectra_rows=len(rows),peaks=int(so[-1]),max_query_peaks=int(np.diff(so).max()),
        peak_quantiles=np.quantile(np.diff(so),[.5,.9,.99,1]).tolist(),all_valid_peaks_preserved=True,rare_elements_primary=0,
        augmentation={k:v for k,v in aug.items() if k!='rows'})
    report=dict(status='PREPARED_FOR_PREFLIGHT',utc=utc(),seconds=time.monotonic()-start,summary=summary,confirmation_reserved_read=False,
        files={p.name:sha(p) for p in inp.iterdir() if p.suffix in ['.npy','.npz','.json','.parquet']},
        code={n:sha(HERE/n) for n in ['utils.py','prepare.py','survey.py','PROTOCOL.txt']},evaluation_answers_sha256=sha(HERE/'evaluation_answers.json'))
    save(HERE/'prepared_manifest.json',report);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
