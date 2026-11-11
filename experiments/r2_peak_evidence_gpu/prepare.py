"""R2 fresh complete-formula pools for the Kaggle GPU pilot; no fitting."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[v]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib, json, sys, time
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
pa.set_cpu_count(1); RDLogger.DisableLog('rdApp.*')
assert rdBase.rdkitVersion=='2026.03.3'
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).parent/'cache';OUT.mkdir(exist_ok=True)
RUN=Path(os.environ.get('CASMI_RUN_DIR',OUT))
SEED=20261029
T0=time.monotonic()
def log(s): print(f'[{time.monotonic()-T0:.1f}s] {s}',flush=True)
def stable(s):return int.from_bytes(hashlib.sha256(str(s).encode()).digest()[:8],'big')
def save(name,data): (OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
def energy(v,unit):
    if unit!='eV' or v is None:return None
    a=np.asarray(v,dtype=float).reshape(-1)
    return float(a[0]) if len(a)==1 and np.isfinite(a[0]) and 10<=a[0]<=100 else None
def properties(s):
    m=Chem.MolFromSmiles(s)
    if m is None or len(Chem.GetMolFrags(m))!=1 or Chem.GetFormalCharge(m)!=0:return None
    if not 8<=m.GetNumHeavyAtoms()<=55 or m.GetNumBonds()>65:return None
    mass=rdMolDescriptors.CalcExactMolWt(m)
    if not 150<=mass<=750:return None
    Chem.RemoveStereochemistry(m)
    return dict(smiles=Chem.MolToSmiles(m),mass=mass,formula=rdMolDescriptors.CalcMolFormula(m),
                scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=m) or 'ACYCLIC',
                heavy=m.GetNumHeavyAtoms(),bonds=m.GetNumBonds(),rings=m.GetRingInfo().NumRings())

def main():
    if (OUT/'READY.json').exists():raise RuntimeError('Prepared cache exists; do not overwrite a frozen panel')
    mk=pq.read_table(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',use_threads=False).to_pandas()
    key_of=dict(zip(mk.normalized_smiles,mk.metric_key));del mk
    seen_old={m['key'] for m in json.loads((ROOT/'experiments/patterns_pilot/run_v3/split_manifest.json').read_text())['molecules']}
    seen_old.update(r['key'] for r in json.loads((ROOT/'experiments/b0_e01_panels/results/per_query.json').read_text()))
    previous=[]
    for exp in ('r1_energy_isomers','r1b_energy_confirmation'):
        previous.extend(json.loads((ROOT/'experiments'/exp/'cache/panel.json').read_text()))
    seen_old.update(r['key'] for r in previous)
    old_formulas={r['formula'] for r in previous}
    old_scaffolds={r['scaffold'] for r in previous}
    structures={};formula_pool=defaultdict(set);groups=defaultdict(dict);audit=Counter();off=0
    cols=['normalized_smiles','molecular_formula','ingest_lib','adduct','instrument_type',
          'collision_energy_ev','collision_energy_orig_units','precursor_mz','num_peaks','base_peak_intensity']
    pf=pq.ParquetFile(ROOT/'data/train.parquet')
    for batch in pf.iter_batches(batch_size=65536,columns=cols,use_threads=False):
        vals={c:batch.column(c).to_pylist() for c in cols}
        for i,s in enumerate(vals['normalized_smiles']):
            k=key_of.get(s)
            if not k:continue
            f=vals['molecular_formula'][i]
            if k not in structures:structures[k]=dict(smiles=s,formula=f)
            formula_pool[f].add(k)
            src=vals['ingest_lib'][i]
            if src not in ('enveda-180','riken'):continue
            audit[src+'_rows']+=1
            if vals['adduct'][i]!='[M+H]+':continue
            if k in seen_old or f in old_formulas:continue
            # Metadata-only bounded sample: ~10% fresh Enveda, all remaining Riken.
            if src=='enveda-180' and stable('query:'+k)%100>=10:continue
            ce=energy(vals['collision_energy_ev'][i],vals['collision_energy_orig_units'][i])
            ins=vals['instrument_type'][i]
            if ce is None or not isinstance(ins,str) or not ins.strip():continue
            prec=vals['precursor_mz'][i];npk=vals['num_peaks'][i]
            if not np.isfinite(prec) or not npk or npk<5:continue
            g=(k,src,ins)
            bpi=vals['base_peak_intensity'][i]
            quality=(int(npk),float(bpi) if bpi is not None and np.isfinite(bpi) else 0.,-(off+i))
            rec=dict(row=off+i,prec=float(prec),num_peaks=int(npk),quality=quality)
            if ce not in groups[g] or quality>groups[g][ce]['quality']:groups[g][ce]=rec
        off+=len(batch)
        if off%524288==0:log(f'metadata {off}/{pf.metadata.num_rows}')
    del key_of
    log(f'{len(structures)} structures, {len(groups)} acquisition groups')
    prop_cache={}
    def prop(k):
        if k not in prop_cache:prop_cache[k]=properties(structures[k]['smiles'])
        return prop_cache[k]
    best={}
    for (k,src,ins),g in groups.items():
        if len(g)<2:continue
        lo,hi=min(g),max(g)
        if hi-lo<15:continue
        p=prop(k)
        if p is None or p['formula'] in old_formulas or p['scaffold'] in old_scaffolds:continue
        if any(abs(g[e]['prec']-1.007276466621-p['mass'])/p['mass']*1e6>10 for e in (lo,hi)):continue
        f=p['formula']
        if len(formula_pool.get(f,()))<8:continue
        rec=dict(key=k,source=src,instrument=ins,low=lo,high=hi,low_row=g[lo]['row'],high_row=g[hi]['row'],
                 formula=f,scaffold=p['scaffold'],mass=p['mass'],pool_raw_count=len(formula_pool[f]))
        rank=(hi-lo,ins,lo,-g[lo]['row'])
        bkey=(k,src)
        if bkey not in best or rank>best[bkey][0]:best[bkey]=(rank,rec)
    all_records=[v[1] for v in best.values()]
    log(f'{len(all_records)} eligible pairs before candidate checks')
    # Complete formula pools, restricted to <=128 eligible candidates; hash only orders them.
    candidate_cache={}
    def candidates(rec):
        f=rec['formula']
        if f not in candidate_cache:
            arr=[]
            for k in sorted(formula_pool[f],key=lambda x:stable('candidate:'+x)):
                p=prop(k)
                if p is not None and p['formula']==f:arr.append(k)
                if len(arr)>128:break
            candidate_cache[f]=arr if len(arr)<=128 else []
        arr=list(candidate_cache[f]);k=rec['key']
        if k not in arr:return []
        arr=sorted(arr,key=lambda x:stable('candidate_order:'+x))
        return arr
    ordered=sorted(all_records,key=lambda r:stable('selection:'+r['key']+r['source']))
    transfer=[];transfer_keys=set()
    for src,limit in [('riken',150)]:
        n=0
        for r in ordered:
            if r['source']!=src or r['key'] in transfer_keys:continue
            cs=candidates(r)
            if len(cs)<8:continue
            transfer.append(dict(r,split='np_diagnostic' if src=='enveda-np-examples' else 'riken_transfer',candidates=cs))
            transfer_keys.add(r['key']);n+=1
            if n>=limit:break
    ts={r['scaffold'] for r in transfer};tf={r['formula'] for r in transfer}
    parts={s:[] for s in ('train','validation','evaluation')}
    limits=dict(train=2500,validation=350,evaluation=500)
    for r in ordered:
        if r['source']!='enveda-180' or r['scaffold'] in ts or r['key'] in transfer_keys:continue
        bucket=stable('scaffold_split:'+r['scaffold'])%100
        split='train' if bucket<70 else 'validation' if bucket<85 else 'evaluation'
        if len(parts[split])>=limits[split]:continue
        cs=candidates(r)
        if len(cs)<8:continue
        parts[split].append(dict(r,split=split,candidates=cs))
    eval_f={r['formula'] for r in parts['evaluation']}|tf
    parts['validation']=[r for r in parts['validation'] if r['formula'] not in eval_f]
    held_f=eval_f|{r['formula'] for r in parts['validation']}
    parts['train']=[r for r in parts['train'] if r['formula'] not in held_f]
    records=parts['train']+parts['validation']+parts['evaluation']+transfer
    for a,b in [('train','validation'),('train','evaluation'),('validation','evaluation')]:
        assert not {r['scaffold'] for r in parts[a]} & {r['scaffold'] for r in parts[b]}
        assert not {r['formula'] for r in parts[a]} & {r['formula'] for r in parts[b]}
    assert not {r['formula'] for r in parts['train']} & tf
    assert len({r['key'] for r in records})==len(records)
    log(f'Frozen selection counts: {dict(Counter(r["split"] for r in records))}')
    assert len(parts['train'])>=400 and len(parts['validation'])>=50 and len(parts['evaluation'])>=100
    selected_keys={k for r in records for k in r['candidates']}
    bank={k:dict(prop(k),key=k) for k in sorted(selected_keys)}
    # Read peaks in one bounded pass; only store selected rows.
    wanted={r[side+'_row'] for r in records for side in ('low','high')};spectra={};off=0
    peak_cols=['ms2_mzs','ms2_normalized_intensities','precursor_mz','base_peak_intensity']
    sorted_rows=np.array(sorted(wanted),np.int64)
    for batch in pf.iter_batches(batch_size=8192,columns=peak_cols,use_threads=False):
        lo,hi=np.searchsorted(sorted_rows,[off,off+len(batch)])
        if hi>lo:
            rows=sorted_rows[lo:hi];sub=batch.take(pa.array(rows-off)).to_pylist()
            for rid,row in zip(rows,sub):
                mz=np.array(row['ms2_mzs'],float);it=np.array(row['ms2_normalized_intensities'],float);prec=float(row['precursor_mz'])
                ok=np.isfinite(mz)&np.isfinite(it)&(it>0)&(mz>10)&(mz<prec-1.5)
                mz,it=mz[ok],it[ok]
                ix=np.argsort(-it,kind='stable')[:64];ix=ix[np.argsort(mz[ix])]
                mz,it=mz[ix],it[ix]
                if len(it):it=it/it.max()
                bpi=row['base_peak_intensity'];bpi=float(bpi) if bpi is not None and np.isfinite(bpi) else None
                spectra[str(rid)]=dict(mz=mz.tolist(),it=it.tolist(),prec=prec,base_peak_intensity=bpi)
        off+=len(batch)
    retained=[]
    for r in records:
        if min(len(spectra[str(r[side+'_row'])]['mz']) for side in ('low','high'))>=5:retained.append(r)
        else:audit['too_few_fragment_peaks_after_precursor_removal']+=1
    assert not {r['formula'] for r in retained} & old_formulas
    assert not {r['scaffold'] for r in retained} & old_scaffolds
    counts=dict(Counter(r['split'] for r in retained));log(f'After peak cleaning: {counts}')
    assert counts.get('train',0)>=400 and counts.get('validation',0)>=50 and counts.get('evaluation',0)>=100
    save('panel.json',retained);save('candidates.json',bank);save('spectra.json',spectra)
    audit_out=dict(counters=dict(audit),eligible_pairs=dict(Counter(r['source'] for r in all_records)),
                   selected_counts=counts,selected_candidates=len(bank),excluded_old_identities=len(seen_old),
                   candidate_oracle=True,seed=SEED,elapsed_seconds=time.monotonic()-T0)
    save('audit.json',audit_out)
    pins={f:hashlib.sha256((OUT/f).read_bytes()).hexdigest() for f in ('panel.json','candidates.json','spectra.json')}
    save('READY.json',dict(files=pins,protocol_sha256=hashlib.sha256((OUT.parent/'PROTOCOL.txt').read_bytes()).hexdigest()))
    (RUN/'metrics.json').write_text(json.dumps(audit_out,indent=2),encoding='utf-8')
    log('PREPARATION COMPLETE')
if __name__=='__main__':main()
