"""Freeze broader multi-adduct data and true mass-retrieval pools, CPU one thread."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[v]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,json,sys,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];UP=HERE/'upload';CACHE=HERE/'cache'
sys.path.insert(0,str(HERE.parent/'r1_energy_isomers'))
from prepare import properties,stable
import importlib.util
spec=importlib.util.spec_from_file_location('r3_packer',HERE.parent/'r3_graph_residual_gpu/pack.py')
r3=importlib.util.module_from_spec(spec);spec.loader.exec_module(r3)
pa.set_cpu_count(1);RDLogger.DisableLog('rdApp.*');START=time.monotonic()
ADDUCTS={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621,'[M+Na]+':22.989218,'[M+NH4]+':18.033823}
SOURCES=('enveda-180','gnps','massbank','riken');P=128;V=4

def log(s):print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)
def json_scalar(v):
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)
def save(path,v):Path(path).write_text(json.dumps(v,separators=(',',':'),allow_nan=False,default=json_scalar),encoding='utf-8')
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def ce(v,unit):
    if unit!='eV' or v is None:return 0.,0.,0.,0.
    arr=np.asarray(v,dtype=float).reshape(-1);arr=arr[np.isfinite(arr)&(arr>=0)&(arr<=200)]
    if not len(arr):return 0.,0.,0.,0.
    return float(arr.mean()),float(np.ptp(arr)),1.,float(len(arr)>1)
def choose_views(records):
    values=sorted(records.values(),key=lambda r:(-r['quality'][0],-r['quality'][1],r['row']))
    first=values[0];chosen=[first];remaining=values[1:]
    while remaining and len(chosen)<V:
        def diversity(r):
            adduct_new=int(all(r['adduct']!=x['adduct'] for x in chosen))
            gap=min(abs(r['ce'][0]-x['ce'][0]) for x in chosen)
            return adduct_new,gap,r['quality'][0],r['quality'][1],-r['row']
        selected=max(remaining,key=diversity);chosen.append(selected);remaining.remove(selected)
    return chosen
def bucket(n):return 0 if n<8 else 1 if n<32 else 2 if n<128 else 3

def main():
    UP.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
    if (UP/'input_manifest.json').exists():raise RuntimeError('Frozen R6 inputs already exist')
    mk=pq.read_table(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',use_threads=False).to_pandas()
    key_of=dict(zip(mk.normalized_smiles,mk.metric_key));smiles_of={}
    for smi,k in key_of.items():smiles_of.setdefault(k,smi)
    del mk
    props={}
    for i,(k,smi) in enumerate(smiles_of.items()):
        prop=properties(smi)
        if prop is not None:props[k]=prop
        if (i+1)%50000==0:log(f'Structures {i+1}/{len(smiles_of)}')
    keys=sorted(props);lookup={k:i for i,k in enumerate(keys)}
    masses=np.array([props[k]['mass'] for k in keys],np.float64);mass_order=np.argsort(masses,kind='stable');sorted_mass=masses[mass_order]
    def pool(neutral):
        a,b=np.searchsorted(sorted_mass,[neutral*(1-1e-5),neutral*(1+1e-5)])
        return mass_order[a:b].astype(np.int32)
    old=[]
    for exp in ('r1_energy_isomers','r1b_energy_confirmation','r2_peak_evidence_gpu','r3_graph_residual_gpu'):
        old.extend(json.loads((HERE.parent/exp/'cache/panel.json').read_text()))
    old_keys={r['key'] for r in old}
    old_keys.update(r['key'] for r in json.loads((HERE.parent/'patterns_pilot/run_v3/split_manifest.json').read_text())['molecules'])
    old_keys.update(r['key'] for r in json.loads((HERE.parent/'b0_e01_panels/results/per_query.json').read_text()))
    # Prior evaluation identities/formulas/scaffolds remain excluded from new training.
    previous_held=[r for r in old if r['split']!='train']
    reserved_keys={r['key'] for r in previous_held};reserved_f={r['formula'] for r in previous_held};reserved_s={r['scaffold'] for r in previous_held}
    cols=['normalized_smiles','ingest_lib','adduct','instrument_type','precursor_mz','num_peaks',
          'base_peak_intensity','collision_energy_ev','collision_energy_orig_units']
    pf=pq.ParquetFile(ROOT/'data/train.parquet');offset=0;groups=defaultdict(dict);reject=Counter()
    for batch in pf.iter_batches(batch_size=65536,columns=cols,use_threads=False):
        d={c:batch.column(c).to_pylist() for c in cols}
        for i,smi in enumerate(d['normalized_smiles']):
            k=key_of.get(smi);src=d['ingest_lib'][i];ad=d['adduct'][i]
            if k not in props or src not in SOURCES or ad not in ADDUCTS:continue
            pr=d['precursor_mz'][i];n=d['num_peaks'][i]
            if pr is None or not np.isfinite(pr) or pr<=0 or not n or n<5:reject[src+'_metadata']+=1;continue
            neutral=float(pr)-ADDUCTS[ad]
            if abs(neutral-props[k]['mass'])/props[k]['mass']>1e-5:reject[src+'_ppm']+=1;continue
            ce_value=ce(d['collision_energy_ev'][i],d['collision_energy_orig_units'][i])
            ins=str(d['instrument_type'][i]);bpi=d['base_peak_intensity'][i]
            quality=(int(n),float(bpi) if bpi is not None and np.isfinite(bpi) else 0.)
            acquisition=(ad,round(ce_value[0],1),ce_value[2],ce_value[3],ins)
            g=groups[(k,src)];record=dict(row=offset+i,prec=float(pr),neutral=neutral,adduct=ad,ce=ce_value,instrument=ins,quality=quality)
            if acquisition not in g or quality>g[acquisition]['quality']:g[acquisition]=record
        offset+=len(batch)
    log(f'Acquisition groups {len(groups)}; eligible structures {len(keys)}')
    bysource=defaultdict(list)
    for (k,src),records in groups.items():
        views=choose_views(records);neutral=float(np.median([r['neutral'] for r in views]));cs=pool(neutral)
        if len(cs)<2:continue
        if src=='enveda-180' and len(views)<2:continue
        p=props[k];bysource[src].append(dict(key=k,source=src,formula=p['formula'],scaffold=p['scaffold'],views=views,
            mass=p['mass'],candidate_count_metadata=len(cs),stratum=bucket(len(cs))))
    del groups,key_of
    for src in bysource:
        bysource[src].sort(key=lambda r:stable('r6_query:'+r['key']+src))
    selected=[];used=set();held_f=set(reserved_f);held_s=set(reserved_s)
    # Round-robin candidate-count strata, hashed within each stratum.
    def take(source,split,cap,fresh,exclude_held):
        bins=defaultdict(list)
        for r in bysource[source]:
            if r['key'] in used or (fresh and r['key'] in old_keys):continue
            if exclude_held and (r['formula'] in held_f or r['scaffold'] in held_s or r['key'] in reserved_keys):continue
            bins[r['stratum']].append(r)
        positions=Counter();n=0
        while n<cap:
            advanced=False
            for b in sorted(bins):
                j=positions[b]
                if j>=len(bins[b]):continue
                r=bins[b][j];positions[b]+=1;advanced=True
                if r['key'] in used:continue
                selected.append(dict(r,split=split));used.add(r['key']);n+=1
                if n>=cap:break
            if not advanced:break
        return n
    for src in ('riken','massbank','gnps'):take(src,'ood_'+src,250,True,False)
    held_f.update(r['formula'] for r in selected);held_s.update(r['scaffold'] for r in selected)
    take('enveda-180','evaluation',1000,True,True)
    held_f.update(r['formula'] for r in selected);held_s.update(r['scaffold'] for r in selected)
    take('enveda-180','validation',1000,False,True)
    held_f.update(r['formula'] for r in selected);held_s.update(r['scaffold'] for r in selected)
    take('enveda-180','train',100000,False,True)
    selected.sort(key=lambda r:(r['split'],stable('r6_output:'+r['key'])))
    log('Metadata panel '+str(dict(Counter(r['split'] for r in selected))))
    # Array allocation is bounded; only selected spectra are decoded from the parquet.
    spectra=np.zeros((len(selected),V,P,6),np.float32);metadata=np.zeros((len(selected),V,11),np.float32)
    view_valid=np.zeros((len(selected),V),bool);neutral_views=np.zeros((len(selected),V),np.float64)
    target={v['row']:(i,j) for i,r in enumerate(selected) for j,v in enumerate(r['views'])};row_ids=np.array(sorted(target),np.int64);offset=0
    for batch in pf.iter_batches(batch_size=8192,columns=['ms2_mzs','ms2_normalized_intensities'],use_threads=False):
        lo,hi=np.searchsorted(row_ids,[offset,offset+len(batch)])
        if hi>lo:
            for rid,row in zip(row_ids[lo:hi],batch.take(pa.array(row_ids[lo:hi]-offset)).to_pylist()):
                i,j=target[int(rid)];v=selected[i]['views'][j];pr=v['prec'];nm=v['neutral']
                x,y=np.array(row['ms2_mzs'],dtype=float),np.array(row['ms2_normalized_intensities'],dtype=float)
                if len(x)!=len(y):continue
                keep=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<pr-1.5)&(y>0);x,y=x[keep],y[keep]
                if len(x)<5:continue
                take_ix=np.argsort(-y,kind='stable')[:P];take_ix=take_ix[np.argsort(x[take_ix])];x,y=x[take_ix],y[take_ix];y=y/y.max();n=len(x)
                spectra[i,j,:n]=np.stack([x/1000,x/pr,np.sqrt(y),np.log1p(100*y)/np.log(101),(pr-x)/1000,x/nm],axis=1)
                ce_mean,ce_range,known,mixed=v['ce'];metadata[i,j,:7]=[pr/1000,nm/1000,ce_mean/100,known,mixed,ce_range/100,np.log1p(n)/5]
                metadata[i,j,7+list(ADDUCTS).index(v['adduct'])]=1;view_valid[i,j]=True;neutral_views[i,j]=nm
        offset+=len(batch)
    keep=view_valid.any(1)&np.array([r['split']!='train' or view_valid[i].sum()>=2 for i,r in enumerate(selected)])
    spectra=spectra[keep];metadata=metadata[keep];view_valid=view_valid[keep];neutral_views=neutral_views[keep]
    panel=[r for r,v in zip(selected,keep) if v];counts=Counter(r['split'] for r in panel);log('Clean panel '+str(dict(counts)))
    ood_multi={src:int(sum(r['split']=='ood_'+src and view_valid[i].sum()>=2 for i,r in enumerate(panel))) for src in ('gnps','massbank','riken')}
    primary_sources=[s for s,n in ood_multi.items() if n>=50]
    save(CACHE/'selection_audit.json',dict(counts=dict(counts),ood_multiview=ood_multi,primary_sources=primary_sources,
        n_structures=len(keys),elapsed_seconds=time.monotonic()-START))
    assert counts['train']>=40000,counts
    assert counts['validation']>=500 and counts['evaluation']>=500,counts
    assert len(primary_sources)>=2 and sum(ood_multi[s] for s in primary_sources)>=150,ood_multi
    for a,b in [('train','validation'),('train','evaluation'),('validation','evaluation')]+[('train','ood_'+s) for s in ('gnps','massbank','riken')]+[('validation','ood_'+s) for s in ('gnps','massbank','riken')]:
        for field in ('key','formula','scaffold'):
            assert not {r[field] for r in panel if r['split']==a}&{r[field] for r in panel if r['split']==b},(a,b,field)
    # Build all catalog graphs and fingerprints; no spectral training information enters held-out structures.
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048);fps=[];bits=[]
    nodes=[];srcs=[];dsts=[];edges=[];no=[0];eo=[0]
    for i,k in enumerate(keys):
        mol=Chem.MolFromSmiles(props[k]['smiles']);fp=generator.GetFingerprint(mol);fps.append(fp);bits.append(np.packbits(generator.GetFingerprintAsNumPy(mol)))
        nd,ss,dd,ee=r3.graph(props[k]['smiles']);nodes.append(nd);srcs.append(ss);dsts.append(dd);edges.append(ee);no.append(no[-1]+len(nd));eo.append(eo[-1]+len(ss))
        if (i+1)%50000==0:log(f'Graphs/fingerprints {i+1}/{len(keys)}')
    candidate_rows=[];offsets=[0];truth=[];negatives=np.full((len(panel),16),-1,np.int32);hard=[];qmol=[];missing=Counter()
    for i,r in enumerate(panel):
        neutral=float(np.median(neutral_views[i,view_valid[i]]));cs=pool(neutral);target_id=lookup[r['key']]
        candidate_rows.append(cs);offsets.append(offsets[-1]+len(cs));where=np.flatnonzero(cs==target_id);t=int(where[0]) if len(where) else -1
        truth.append(t);qmol.append(target_id)
        if t<0:missing[r['split']]+=1
        sims=np.array(DataStructs.BulkTanimotoSimilarity(fps[target_id],[fps[j] for j in cs]));sims[cs==target_id]=-1
        order=np.argsort(-sims,kind='stable');order=order[cs[order]!=target_id][:16]
        negatives[i,:len(order)]=cs[order];hard.append(bool(len(sims) and sims.max()>=.65))
        r['n_views']=int(view_valid[i].sum());r['candidate_count']=len(cs);r['retrieval_mass']=neutral;r['retrieval_hit']=t>=0
        r['has_multi_adduct']=len({v['adduct'] for j,v in enumerate(r['views']) if view_valid[i,j]})>1
        r['has_both_polarities']=any(v['adduct']=='[M-H]-' for j,v in enumerate(r['views']) if view_valid[i,j]) and any(v['adduct']!='[M-H]-' for j,v in enumerate(r['views']) if view_valid[i,j])
        r['views']=[dict(v,valid=bool(view_valid[i,j])) for j,v in enumerate(r['views'])]
    # No forced inclusion in any evaluation pool. Positive global targets are independent training labels.
    log(f'Candidate rows {offsets[-1]}; missing truth {dict(missing)}; OOD multiview {ood_multi}')
    np.savez_compressed(UP/'arrays.npz',spectra=spectra,metadata=metadata,view_valid=view_valid,fp_bits=np.stack(bits),
        nodes=np.concatenate(nodes),edge_src=np.concatenate(srcs),edge_dst=np.concatenate(dsts),edge_attr=np.concatenate(edges),
        node_offsets=np.array(no,np.int64),edge_offsets=np.array(eo,np.int64),cand_ids=np.concatenate(candidate_rows),
        offsets=np.array(offsets,np.int64),truth=np.array(truth,np.int64),query_mol=np.array(qmol,np.int32),
        negative_ids=negatives,hard=np.array(hard,bool))
    save(UP/'panel.json',panel);save(UP/'molecules.json',[dict(key=k,**props[k]) for k in keys])
    (UP/'PROTOCOL.txt').write_text((HERE/'PROTOCOL.txt').read_text(),encoding='utf-8')
    manifest=dict(experiment='R6-MULTIVIEW-TRANSFER',counts=dict(counts),molecules=len(keys),candidate_rows=offsets[-1],
        primary_sources=primary_sources,ood_multiview=ood_multi,missing_truth=dict(missing),excluded_previous_query_keys=len(old_keys),
        training_sources=['enveda-180'],adducts=ADDUCTS,files={n:digest(UP/n) for n in ('arrays.npz','panel.json','molecules.json','PROTOCOL.txt')},
        source_hashes={str(p.relative_to(ROOT)):digest(p) for p in (HERE/'prepare.py',HERE.parent/'r1_energy_isomers/prepare.py',HERE.parent/'r3_graph_residual_gpu/pack.py')},
        rejection_counts=dict(reject),elapsed_seconds=time.monotonic()-START,oracle_formula=False,force_true_candidate=False,
        limits=['train catalog is smaller than public 18M catalog','precursor quality filter uses known structures offline','up to four selected views per molecule'])
    save(UP/'input_manifest.json',manifest)
    save(UP/'dataset-metadata.json',dict(id='jarturo/casmi26-r6-multiview-transfer-inputs',title='CASMI26 R6 Multiview Transfer Private Inputs',licenses=[dict(name='other')]))
    save(Path(os.environ.get('CASMI_RUN_DIR',CACHE))/'metrics.json',manifest)
    log('PREPARE COMPLETE '+json.dumps(manifest))

if __name__=='__main__':main()
