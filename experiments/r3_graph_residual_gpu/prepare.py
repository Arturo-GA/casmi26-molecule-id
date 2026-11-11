"""Freeze a larger scaffold/formula holdout and full candidate pools for R3."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[v]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,json,sys,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];CACHE=HERE/'cache'
sys.path.insert(0,str(HERE.parent/'r1_energy_isomers'))
from prepare import properties,energy,stable
pa.set_cpu_count(1);T0=time.monotonic()
def log(s):print(f'[{time.monotonic()-T0:.1f}s] {s}',flush=True)
def save(name,v):(CACHE/name).write_text(json.dumps(v,separators=(',',':'),allow_nan=False),encoding='utf-8')

def main():
    CACHE.mkdir(exist_ok=True)
    if (CACHE/'READY.json').exists():raise RuntimeError('Already frozen R3 panel')
    old=[]
    for exp in ('r1_energy_isomers','r1b_energy_confirmation','r2_peak_evidence_gpu'):
        old.extend(json.loads((HERE.parent/exp/'cache/panel.json').read_text()))
    old_keys={r['key'] for r in old};old_f={r['formula'] for r in old};old_s={r['scaffold'] for r in old}
    old_keys.update(r['key'] for r in json.loads((HERE.parent/'patterns_pilot/run_v3/split_manifest.json').read_text())['molecules'])
    old_keys.update(r['key'] for r in json.loads((HERE.parent/'b0_e01_panels/results/per_query.json').read_text()))
    mk=pq.read_table(HERE.parent/'b0_e00_metric_key/results/metric_keys.parquet',use_threads=False).to_pandas()
    key_of=dict(zip(mk.normalized_smiles,mk.metric_key));del mk
    structures={};pool=defaultdict(set);groups=defaultdict(dict);offset=0
    cols=['normalized_smiles','molecular_formula','ingest_lib','adduct','instrument_type',
          'collision_energy_ev','collision_energy_orig_units','precursor_mz','num_peaks','base_peak_intensity']
    pf=pq.ParquetFile(ROOT/'data/train.parquet')
    for batch in pf.iter_batches(batch_size=65536,columns=cols,use_threads=False):
        d={c:batch.column(c).to_pylist() for c in cols}
        for i,smi in enumerate(d['normalized_smiles']):
            k=key_of.get(smi)
            if not k:continue
            structures.setdefault(k,smi);pool[d['molecular_formula'][i]].add(k)
            src=d['ingest_lib'][i]
            if src not in ('enveda-180','riken') or d['adduct'][i]!='[M+H]+':continue
            ce=energy(d['collision_energy_ev'][i],d['collision_energy_orig_units'][i]);ins=d['instrument_type'][i]
            if ce is None or not isinstance(ins,str) or not ins.strip():continue
            prec=d['precursor_mz'][i];n=d['num_peaks'][i]
            if not np.isfinite(prec) or not n or n<5:continue
            bpi=d['base_peak_intensity'][i];quality=(int(n),float(bpi) if bpi is not None and np.isfinite(bpi) else 0.,-(offset+i))
            g=groups[(k,src,ins)]
            if ce not in g or quality>g[ce]['quality']:g[ce]=dict(row=offset+i,prec=float(prec),quality=quality)
        offset+=len(batch)
    log(f'{len(groups)} acquisition groups, {len(structures)} structures')
    props={}
    def prop(k):
        if k not in props:props[k]=properties(structures[k])
        return props[k]
    best={}
    for (k,src,ins),g in groups.items():
        if len(g)<2:continue
        lo,hi=min(g),max(g)
        if hi-lo<15:continue
        p=prop(k)
        if p is None or len(pool[p['formula']])<8:continue
        if any(abs(g[e]['prec']-1.007276466621-p['mass'])/p['mass']*1e6>10 for e in (lo,hi)):continue
        row=dict(key=k,source=src,instrument=ins,low=lo,high=hi,low_row=g[lo]['row'],high_row=g[hi]['row'],
                 formula=p['formula'],scaffold=p['scaffold'],mass=p['mass'])
        quality=(hi-lo,ins,lo,-g[lo]['row']);bk=(k,src)
        if bk not in best or quality>best[bk][0]:best[bk]=(quality,row)
    rows=sorted([v[1] for v in best.values()],key=lambda r:stable('r3_selection:'+r['key']+r['source']))
    log(f'{len(rows)} eligible pairs before candidate checks')
    candidates={}
    def get_candidates(r):
        f=r['formula']
        if f not in candidates:
            arr=[]
            for k in sorted(pool[f],key=lambda k:stable('r3_candidate_order:'+k)):
                p=prop(k)
                if p is not None and p['formula']==f:arr.append(k)
                if len(arr)>256:break
            candidates[f]=arr if 8<=len(arr)<=256 else []
        return candidates[f] if r['key'] in candidates[f] else []
    selected=[];used=set();held_f=set();held_s=set()
    # Test/transfer are fresh even relative to every prior diagnostic in this chat.
    for src,split,cap in [('riken','riken_transfer',150),('enveda-180','evaluation',1000)]:
        n=0
        for r in rows:
            if r['source']!=src or r['key'] in used|old_keys or r['formula'] in old_f or r['scaffold'] in old_s:continue
            if split=='evaluation' and (r['formula'] in held_f or r['scaffold'] in held_s):continue
            cs=get_candidates(r)
            if not cs:continue
            selected.append(dict(r,split=split,candidates=cs));used.add(r['key']);n+=1
            if n>=cap:break
        held_f.update(r['formula'] for r in selected);held_s.update(r['scaffold'] for r in selected)
    n=0
    for r in rows:
        if r['source']!='enveda-180' or r['key'] in used or r['formula'] in held_f or r['scaffold'] in held_s:continue
        cs=get_candidates(r)
        if not cs:continue
        selected.append(dict(r,split='validation',candidates=cs));used.add(r['key']);n+=1
        if n>=500:break
    held_f.update(r['formula'] for r in selected);held_s.update(r['scaffold'] for r in selected)
    n=0
    for r in rows:
        if r['source']!='enveda-180' or r['key'] in used or r['formula'] in held_f or r['scaffold'] in held_s:continue
        cs=get_candidates(r)
        if not cs:continue
        selected.append(dict(r,split='train',candidates=cs));used.add(r['key']);n+=1
        if n>=30000:break
    selected.sort(key=lambda r:(r['split'],stable('r3_output:'+r['key'])))
    log('Metadata panel '+str(dict(Counter(r['split'] for r in selected))))
    P=96;mz=np.zeros((len(selected),2,P),np.float32);it=np.zeros_like(mz);prec=np.zeros((len(selected),2),np.float32)
    target={r[side+'_row']:(i,j) for i,r in enumerate(selected) for j,side in enumerate(('low','high'))}
    ids=np.array(sorted(target),np.int64);offset=0
    for batch in pf.iter_batches(batch_size=8192,columns=['ms2_mzs','ms2_normalized_intensities','precursor_mz'],use_threads=False):
        lo,hi=np.searchsorted(ids,[offset,offset+len(batch)])
        if hi>lo:
            for rid,row in zip(ids[lo:hi],batch.take(pa.array(ids[lo:hi]-offset)).to_pylist()):
                x,y=np.array(row['ms2_mzs']),np.array(row['ms2_normalized_intensities']);pr=float(row['precursor_mz'])
                valid=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<pr-1.5)&(y>0);x,y=x[valid],y[valid]
                take=np.argsort(-y,kind='stable')[:P];take=take[np.argsort(x[take])];x,y=x[take],y[take]
                i,j=target[int(rid)];n=len(x);mz[i,j,:n]=x
                if n:it[i,j,:n]=y/y.max()
                prec[i,j]=pr
        offset+=len(batch)
    valid=((it>0).sum(2)>=5).all(1);panel=[r for r,v in zip(selected,valid) if v]
    bank={k:prop(k) for r in panel for k in r['candidates']}
    counts=dict(Counter(r['split'] for r in panel));log('Clean panel '+str(counts))
    assert counts.get('train',0)>=5000 and counts.get('validation',0)>=100 and counts.get('evaluation',0)>=200
    for a,b in [('train','validation'),('train','evaluation'),('validation','evaluation'),('train','riken_transfer'),('validation','riken_transfer')]:
        for f in ('key','formula','scaffold'):
            assert not {r[f] for r in panel if r['split']==a}&{r[f] for r in panel if r['split']==b}
    save('panel.json',panel);save('molecules.json',bank)
    np.savez_compressed(CACHE/'spectra.npz',mz=mz[valid],it=it[valid],prec=prec[valid])
    audit=dict(query_counts=counts,n_structures=len(bank),removed_sparse_peaks=int((~valid).sum()),
               fresh_test_excluded_keys=len(old_keys),elapsed_seconds=time.monotonic()-T0)
    save('audit.json',audit)
    pins={name:hashlib.sha256((CACHE/name).read_bytes()).hexdigest() for name in ('panel.json','molecules.json','spectra.npz')}
    save('READY.json',dict(files=pins,protocol_sha256=hashlib.sha256((HERE/'PROTOCOL.txt').read_bytes()).hexdigest()))
    run=Path(os.environ.get('CASMI_RUN_DIR',CACHE));(run/'metrics.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    log('PREPARE COMPLETE')

if __name__=='__main__':main()
