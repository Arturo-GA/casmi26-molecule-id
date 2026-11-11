import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import collections,ctypes,hashlib,json,re,sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
pa.set_cpu_count(1)
ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
sys.path.insert(0,str(ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload'))
from pack_helpers import ce,choose_views
TARGET=('P','B','Si','Se','I');CORE={'C','H','N','O','S','F','Cl','Br'}
AD={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621,'[M+Na]+':22.989218,'[M+NH4]+':18.033823}
SOURCES=('gnps','riken','massbank','enveda-180')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hashval(s):return hashlib.sha256(('R18_v1:'+s).encode()).hexdigest()
def elements(formula):return set(re.findall(r'[A-Z][a-z]?',formula))
def build_inventory():
    exkeys=set();exformula=set();exscaf=set();inputs={}
    def walk(obj,strict=False):
        if isinstance(obj,list):
            for v in obj:walk(v,strict)
        elif isinstance(obj,dict):
            for fld in ('key','metric_key','inchikey14'):
                if isinstance(obj.get(fld),str):exkeys.add(obj[fld])
            if strict:
                if isinstance(obj.get('formula'),str):exformula.add(obj['formula'])
                if isinstance(obj.get('scaffold'),str):exscaf.add(obj['scaffold'])
            for v in obj.values():
                if isinstance(v,(dict,list)):walk(v,strict)
    previous=[]
    for pattern in ('**/panel.json','**/per_query.json','**/split_manifest.json','**/identities.json','**/supervised_identities.json'):
        for path in (ROOT/'experiments').glob(pattern):
            if HERE in path.parents or any(s in path.parts for s in ('fixture','evaluation_fixture','column_audit_sources')):continue
            previous.append(path)
    previous.append(ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/labels.json')
    for path in sorted(set(previous)):
        strict=('r6_multiview_transfer_gpu' in path.parts or 'r13_molecular_families_local_gpu' in path.parts)
        walk(read(path),strict);inputs[str(path.relative_to(ROOT))]=sha(path)
    for folder,n in [('r16_blind_expert20',125),('r17_blind_replication20',127)]:
        path=ROOT/'experiments'/folder/'sealed/answer_key.json';x=read(path);assert len(x)==n
        walk(x,True);inputs[str(path.relative_to(ROOT))]=sha(path)
    mol=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');props={m['key']:m for m in mol}
    novelty={k:('strict' if m['formula'] not in exformula and m['scaffold'] not in exscaf else 'new_formula' if m['formula'] not in exformula else 'new_identity') for k,m in props.items() if k not in exkeys}
    eligible={k:t for k,t in novelty.items() if elements(props[k]['formula'])&set(TARGET)}
    mk=pq.read_table(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',use_threads=False).to_pydict();keys=dict(zip(mk['normalized_smiles'],mk['metric_key']))
    masses=np.array([m['mass'] for m in mol]);order=np.argsort(masses,kind='stable');sorted_mass=masses[order]
    groups=collections.defaultdict(dict);offset=0;raw_counts=collections.defaultdict(set)
    cols=['normalized_smiles','ingest_lib','adduct','precursor_mz','num_peaks','base_peak_intensity','instrument_type','collision_energy_ev','collision_energy_orig_units']
    for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=65536,columns=cols,use_threads=False):
        d=batch.to_pydict()
        for i,smi in enumerate(d['normalized_smiles']):
            k=keys.get(smi);src=d['ingest_lib'][i];ad=d['adduct'][i]
            if k in novelty and src in SOURCES:
                for el in elements(props[k]['formula'])-CORE:raw_counts[el].add(k)
            if k not in eligible or src not in SOURCES or ad not in AD:continue
            prec=d['precursor_mz'][i];n=d['num_peaks'][i]
            if prec is None or not np.isfinite(prec) or not n or n<5:continue
            nm=float(prec)-AD[ad]
            if not 150<=nm<=600:continue
            energy=ce(d['collision_energy_ev'][i],d['collision_energy_orig_units'][i]);ins=str(d['instrument_type'][i]);bpi=d['base_peak_intensity'][i]
            quality=(int(n),float(bpi) if bpi is not None and np.isfinite(bpi) else 0.)
            acq=(ad,round(energy[0],1),energy[2],energy[3],ins)
            rec=dict(row=offset+i,prec=float(prec),neutral=nm,adduct=ad,ce=energy,instrument=ins,quality=quality)
            if acq not in groups[k,src] or quality>groups[k,src][acq]['quality']:groups[k,src][acq]=rec
        offset+=len(batch)
    available=[]
    for (k,src),records in groups.items():
        views=choose_views(records);nm=float(np.median([v['neutral'] for v in views]));lo,hi=np.searchsorted(sorted_mass,[nm*(1-1e-5),nm*(1+1e-5)]);cs=order[lo:hi]
        if not 2<=len(cs)<=40:continue
        available.append(dict(key=k,source=src,views=views,cids=cs.tolist(),neutral=nm,novelty=eligible[k],target_elements=sorted(elements(props[k]['formula'])&set(TARGET))))
    return mol,props,available,inputs,raw_counts,exkeys,exformula,exscaf
