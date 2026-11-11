"""Custodian-only preparation. Never print answers or selected original identities."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import collections,ctypes,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'reservoir';SEALED=HERE/'sealed'
for d in (OUT,SEALED):d.mkdir(exist_ok=True)
assert not (SEALED/'answer_key.json').exists(),'Do not replace frozen reservoir'
pa.set_cpu_count(1)
ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
sys.path.insert(0,str(ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload'))
from pack_helpers import ce,choose_views
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def hashval(s):return hashlib.sha256(('R17_v1:'+s).encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
start=time.monotonic();exkeys=set();exformula=set();exscaf=set();inputs={}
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
mol=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');props={m['key']:m for m in mol}
mk=pq.read_table(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',use_threads=False).to_pydict();keys=dict(zip(mk['normalized_smiles'],mk['metric_key']))
# Custodian-only exclusion of the entire first reservoir; never print its labels.
previous_reservoir_path=ROOT/'experiments/r16_blind_expert20/sealed/answer_key.json'
previous_reservoir=read(previous_reservoir_path)
assert len(previous_reservoir)==125
walk(previous_reservoir,True);inputs[str(previous_reservoir_path.relative_to(ROOT))]=sha(previous_reservoir_path)
eligible={k for k,m in props.items() if k not in exkeys and m['formula'] not in exformula and m['scaffold'] not in exscaf}
masses=np.array([m['mass'] for m in mol]);order=np.argsort(masses,kind='stable');sorted_mass=masses[order]
AD={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621,'[M+Na]+':22.989218,'[M+NH4]+':18.033823}
def pool(nm):a,b=np.searchsorted(sorted_mass,[nm*(1-1e-5),nm*(1+1e-5)]);return order[a:b]
sources=('gnps','riken','massbank','enveda-180');groups=collections.defaultdict(dict);offset=0
cols=['normalized_smiles','ingest_lib','adduct','precursor_mz','num_peaks','base_peak_intensity','instrument_type','collision_energy_ev','collision_energy_orig_units']
pf=pq.ParquetFile(ROOT/'data/train.parquet')
for batch in pf.iter_batches(batch_size=65536,columns=cols,use_threads=False):
    d=batch.to_pydict()
    for i,smi in enumerate(d['normalized_smiles']):
        k=keys.get(smi);src=d['ingest_lib'][i];ad=d['adduct'][i]
        if k not in eligible or src not in sources or ad not in AD:continue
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
by_source=collections.defaultdict(list)
for (k,src),records in groups.items():
    views=choose_views(records);nm=float(np.median([v['neutral'] for v in views]));cs=pool(nm)
    if not 4<=len(cs)<=40:continue
    by_source[src].append(dict(key=k,source=src,views=views,cids=cs.tolist(),neutral=nm))
for s in by_source:by_source[s].sort(key=lambda r:hashval(r['key']+s))
selected=[];seen=set();used_f=set();used_s=set()
for j in range(max(map(len,by_source.values()))):
    for src in sources:
        if len([r for r in selected if r['source']==src])>=32 or j>=len(by_source[src]):continue
        r=by_source[src][j];m=props[r['key']]
        if r['key'] in seen or m['formula'] in used_f or m['scaffold'] in used_s:continue
        selected.append(r);seen.add(r['key']);used_f.add(m['formula']);used_s.add(m['scaffold'])
    if len(selected)>=128:break
assert len(selected)>=40,{'reservoir':len(selected),'eligible':len(eligible),'groups':{s:len(v) for s,v in by_source.items()}}
selected.sort(key=lambda r:hashval('order'+r['key']))
target={v['row']:(i,j) for i,r in enumerate(selected) for j,v in enumerate(r['views'])};rid=np.array(sorted(target));offset=0;raw={}
allowed=['ms2_mzs','ms2_normalized_intensities','base_peak_intensity','adduct','ionization_mode','instrument_type','precursor_mz','collision_energy_orig','collision_energy_ev','collision_energy_orig_units']
for batch in pf.iter_batches(batch_size=8192,columns=allowed,use_threads=False):
    lo,hi=np.searchsorted(rid,[offset,offset+len(batch)])
    if hi>lo:
        for row,rec in zip(rid[lo:hi],batch.take(pa.array(rid[lo:hi]-offset)).to_pylist()):raw[int(row)]=rec
    offset+=len(batch)
answers={};public_queries=[];pools={};catalogue={};reject=0
for r in selected:
    views=[]
    for v in r['views']:
        row=raw[v['row']];x=np.array(row['ms2_mzs']);y=np.array(row['ms2_normalized_intensities']);ok=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<row['precursor_mz']-1.5)&(y>0)
        if ok.sum()>=5:views.append((v,row))
    if not views:reject+=1;continue
    mid='Q'+str(len(answers)+1).zfill(3)
    for vi,(v,row) in enumerate(views):public_queries.append(dict(molecule_id=mid,spectrum_id=mid+'_V'+str(vi+1),**row))
    candidates=[mol[i] for i in r['cids']];pools[mid]=[c['smiles'] for c in candidates]
    for c in candidates:catalogue[c['smiles']]=dict(smiles=c['smiles'],formula=c['formula'],mass=c['mass'],key=c['key'])
    answers[mid]=dict(key=r['key'],smiles=props[r['key']]['smiles'],formula=props[r['key']]['formula'],scaffold=props[r['key']]['scaffold'],source=r['source'],rows=[v['row'] for v,row in views])
pq.write_table(pa.Table.from_pylist(public_queries),OUT/'queries.parquet')
save(OUT/'candidate_pools.json',pools);save(OUT/'catalogue.json',catalogue);save(SEALED/'answer_key.json',answers)
audit=dict(status='PASS',queries=len(answers),spectra=len(public_queries),candidates=len(catalogue),rejected_empty=reject,
    eligible_catalogue_identities=len(eligible),excluded_keys=len(exkeys),excluded_formulas=len(exformula),excluded_scaffolds=len(exscaf),
    excluded_entire_R16_reservoir=125,zero_identity_formula_scaffold_overlap=all(a['key'] not in exkeys and a['formula'] not in exformula and a['scaffold'] not in exscaf for a in answers.values()),
    reservoir_counts=dict(collections.Counter(a['source'] for a in answers.values())),selection_does_not_use_model_correctness=True,
    no_forced_true_candidate=True,answer_key_sha256=sha(SEALED/'answer_key.json'),protocol_sha256=sha(HERE/'PROTOCOL.txt'),
    public_query_columns=allowed+['molecule_id','spectrum_id'],exclusion_inputs=inputs,seconds=time.monotonic()-start)
save(HERE/'preparation_audit.json',audit);print(json.dumps({k:v for k,v in audit.items() if k!='exclusion_inputs'}),flush=True)
