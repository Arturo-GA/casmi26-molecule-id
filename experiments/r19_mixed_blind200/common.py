"""One-core helpers; labels are confined to selection, calibration, and evaluation."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import collections,ctypes,hashlib,json,re,sys,time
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
TARGET={'P','B','Si','Se','I'}
SOURCES={'gnps','riken','massbank','enveda-180'}
AD={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621,'[M+Na]+':22.989218,'[M+NH4]+':18.033823}
RAW=['ms2_mzs','ms2_normalized_intensities','base_peak_intensity','adduct','ionization_mode','instrument_type','precursor_mz','collision_energy_orig','collision_energy_ev','collision_energy_orig_units']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def h(s):return hashlib.sha256(('R19_large_shuffle_20261101_v1:'+str(s)).encode()).hexdigest()
def elements(formula):return set(re.findall(r'[A-Z][a-z]?',formula))

def exclusions():
    keys=set();formulas=set();scaffolds=set();pins={}
    def walk(x,strict):
        if isinstance(x,list):
            for y in x:walk(y,strict)
        elif isinstance(x,dict):
            for fld in ('key','metric_key','inchikey14'):
                if isinstance(x.get(fld),str):keys.add(x[fld])
            if strict:
                if isinstance(x.get('formula'),str):formulas.add(x['formula'])
                if isinstance(x.get('scaffold'),str):scaffolds.add(x['scaffold'])
            for y in x.values():
                if isinstance(y,(list,dict)):walk(y,strict)
    paths=set()
    for pat in ('**/panel.json','**/per_query.json','**/split_manifest.json','**/identities.json','**/supervised_identities.json'):
        for p in (ROOT/'experiments').glob(pat):
            if HERE in p.parents or any(t in p.parts for t in ('fixture','evaluation_fixture','column_audit_sources','qa_profile')):continue
            paths.add(p)
    paths.add(ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/labels.json')
    for p in sorted(paths):
        strict=any(t in p.parts for t in ('r6_multiview_transfer_gpu','r13_molecular_families_local_gpu'))
        walk(read(p),strict);pins[str(p.relative_to(ROOT))]=sha(p)
    for folder,n in [('r16_blind_expert20',125),('r17_blind_replication20',127),('r18_rare_elements_blind30',30)]:
        p=ROOT/'experiments'/folder/'sealed/answer_key.json';x=read(p);assert len(x)==n;walk(x,True);pins[str(p.relative_to(ROOT))]=sha(p)
    return keys,formulas,scaffolds,pins

def inventory():
    key_ex,f_ex,s_ex,pins=exclusions()
    cat=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');props={m['key']:m for m in cat}
    fresh={k for k in props if k not in key_ex}
    km=pq.read_table(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',columns=['normalized_smiles','metric_key'],use_threads=False).to_pydict()
    keys=dict(zip(km['normalized_smiles'],km['metric_key']));del km
    groups=collections.defaultdict(dict);offset=0;rows_read=0
    columns=['normalized_smiles','ingest_lib','adduct','precursor_mz','num_peaks','base_peak_intensity','instrument_type','collision_energy_ev','collision_energy_orig_units']
    for batch in pq.ParquetFile(ROOT/'data/train.parquet').iter_batches(batch_size=65536,columns=columns,use_threads=False):
        d=batch.to_pydict();rows_read+=len(batch)
        for i,smi in enumerate(d['normalized_smiles']):
            key=keys.get(smi);src=d['ingest_lib'][i];ad=d['adduct'][i]
            if key not in fresh or src not in SOURCES or ad not in AD:continue
            pr=d['precursor_mz'][i];n=d['num_peaks'][i]
            if pr is None or not np.isfinite(pr) or not n or n<5:continue
            nm=float(pr)-AD[ad]
            if not 150<=nm<=750:continue
            energy=ce(d['collision_energy_ev'][i],d['collision_energy_orig_units'][i]);ins=str(d['instrument_type'][i]);bpi=d['base_peak_intensity'][i]
            quality=(int(n),float(bpi) if bpi is not None and np.isfinite(bpi) else 0.)
            acq=(ad,round(energy[0],1),energy[2],energy[3],ins)
            rec=dict(row=offset+i,prec=float(pr),neutral=nm,adduct=ad,ce=energy,instrument=ins,quality=quality)
            if acq not in groups[key,src] or quality>groups[key,src][acq]['quality']:groups[key,src][acq]=rec
        offset+=len(batch)
    bykey=collections.defaultdict(list)
    for (key,src),records in groups.items():
        m=props[key];tier='strict' if m['formula'] not in f_ex and m['scaffold'] not in s_ex else 'new_formula' if m['formula'] not in f_ex else 'new_identity'
        bykey[key].append(dict(key=key,source=src,views=choose_views(records),novelty=tier,rare=bool(elements(m['formula'])&TARGET)))
    available=[min(v,key=lambda r:h('source:'+r['key']+r['source'])) for v in bykey.values()]
    # Build components over the full fresh query reservoir; no cross-split formulas/scaffolds.
    parent=list(range(len(available)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(available):
        m=props[r['key']]
        for fld in ('formula','scaffold'):
            x=(fld,m[fld])
            if x in seen:parent[root(i)]=root(seen[x])
            else:seen[x]=i
    comps=collections.defaultdict(list)
    for i in range(len(available)):comps[root(i)].append(i)
    for ix in comps.values():
        cid=min(h(available[i]['key']) for i in ix)
        # 1/3 development reservoir, 2/3 untouched confirmation reservoir.
        split='development' if int(h('split:'+cid)[:16],16)%3==0 else 'confirmation'
        for i in ix:available[i]['component']=cid;available[i]['split']=split
    available.sort(key=lambda r:h('order:'+r['key']))
    return cat,props,available,dict(raw_rows_scanned=rows_read,catalogue_structures=len(cat),catalogue_new_identities=len(fresh),eligible_unique_queries=len(available),
        connected_components=len(comps),largest_component=max(map(len,comps.values()),default=0),exclusion_key_count=len(key_ex),exclusion_pins=pins)
