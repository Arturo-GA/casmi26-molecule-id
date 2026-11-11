"""Select identity-new GNPS queries without inspecting model predictions. CPU one thread."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
if os.name=='nt':
    import ctypes
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
import collections, hashlib, io, json, re, sys, time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; CACHE=HERE/'cache'; UP=HERE/'upload'
sys.path.insert(0,str(ROOT));from tools.metric_key import metric_key
pa.set_cpu_count(1);RDLogger.DisableLog('rdApp.*')
assert rdBase.rdkitVersion=='2026.03.3'
START=time.monotonic()
def stable(s):return hashlib.sha256(('R10-20261101:'+s).encode()).hexdigest()
def log(s):print(f'[{time.monotonic()-START:.1f}s] {s}',flush=True)
def records(path):
    with io.TextIOWrapper(pa.CompressedInputStream(pa.OSFile(str(path),'rb'),'zstd'),encoding='utf-8') as f:
        m={};peaks=[]
        for line in f:
            line=line.strip()
            if line=='BEGIN IONS':m={};peaks=[]
            elif line=='END IONS':yield m,peaks
            elif '=' in line:
                k,v=line.split('=',1);m[k]=v
            elif line:
                try:
                    a,b=line.split()[:2];peaks.append((float(a),float(b)))
                except ValueError:pass
def adduct(m):
    aliases={'M+H':'[M+H]+','M-H':'[M-H]-','M+NA':'[M+Na]+','M+NH4':'[M+NH4]+'}
    for field in ('ADDUCT','PRECURSORTYPE','ION_TYPE','NAME'):
        s=m.get(field,'').strip().upper().replace(' ','')
        if field=='NAME':
            match=re.search(r'(\[?M(?:\+H|\-H|\+NA|\+NH4)\]?[+-]?)$',s)
            if not match:continue
            s=match.group(1)
        s=s.strip('[]').rstrip('+-').replace(']','')
        if s in aliases:return aliases[s],field
    return None,None
def main():
    UP.mkdir(exist_ok=True)
    assert not (UP/'panel_manifest.json').exists(),'Frozen panel already exists'
    path=next(CACHE.glob('*.mgf.zst'))
    assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()=='aee5a595960ef1284fe9977b6560a1ff771c07bb28c4a8e2e2ef47020b35724e'
    official=pq.read_table(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',use_threads=False).to_pandas()
    known=dict(zip(official.normalized_smiles,official.metric_key));excluded=set(known.values())
    neural=pq.read_table(CACHE/'public_neural/molecules.parquet',use_threads=False).to_pandas()
    known.update(zip(neural.smiles,neural.key));excluded.update(neural.key)
    # Exclude every identity represented in MassSpecGym in this release, including its GNPS duplicates.
    structures={};msg=set();counts=collections.Counter();eligible=collections.defaultdict(list)
    for i,(m,peaks) in enumerate(records(path)):
        counts['records']+=1;s=m.get('SMILES','')
        if s not in structures:
            k=known.get(s);prop=None;mol=None
            if k is None:
                mol=Chem.MolFromSmiles(s)
                if mol is not None:
                    stripped=Chem.Mol(mol);Chem.RemoveStereochemistry(stripped)
                    k=known.get(Chem.MolToSmiles(stripped))
            if k is None:
                if mol is not None and len(Chem.GetMolFrags(mol))==1 and Chem.GetFormalCharge(mol)==0 and 8<=mol.GetNumHeavyAtoms()<=55 and mol.GetNumBonds()<=65 and 150<=rdMolDescriptors.CalcExactMolWt(mol)<=750:
                    k=metric_key(s)
            if k and k not in excluded:
                if mol is None:mol=Chem.MolFromSmiles(s)
                if mol is not None and len(Chem.GetMolFrags(mol))==1 and Chem.GetFormalCharge(mol)==0 and 8<=mol.GetNumHeavyAtoms()<=55 and mol.GetNumBonds()<=65:
                    mass=rdMolDescriptors.CalcExactMolWt(mol)
                    if 150<=mass<=750:
                        prop=dict(key=k,smiles=s,mass=mass,formula=rdMolDescriptors.CalcMolFormula(mol),scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or 'ACYCLIC')
            structures[s]=(k,prop)
            if len(structures)%1000==0:log(f'unique structures={len(structures)} records={i+1} new eligible={len(eligible)}')
        k,prop=structures[s];source=m.get('SOURCE_DATASET','')
        if source!='GNPS':
            if k:msg.add(k)
            continue
        if k in excluded:counts['known_identity_spectra']+=1;continue
        if prop is None:counts['unsupported_structure']+=1;continue
        if 'NIST' in '|'.join(m.values()).upper():counts['nist_provenance_rejected']+=1;continue
        ad,ad_source=adduct(m)
        if ad is None:counts['no_explicit_supported_adduct']+=1;continue
        try:prec=float(m['PEPMASS'].split()[0]);charge=m.get('CHARGE','').replace('+','')
        except (ValueError,KeyError):counts['invalid_precursor']+=1;continue
        if charge not in ('1','-1') or not np.isfinite(prec) or not 100<prec<1200:continue
        xy=np.asarray(peaks,float)
        if xy.ndim!=2 or len(xy)<5:continue
        keep=np.isfinite(xy).all(1)&(xy[:,0]>10)&(xy[:,0]<prec-1.5)&(xy[:,1]>0)
        if keep.sum()<5:counts['too_few_clean_peaks']+=1;continue
        ce=[];unit='';raw=m.get('COLLISIONENERGY',m.get('COLLISION_ENERGY',''))
        if re.fullmatch(r'\s*\d+(?:\.\d+)?\s*eV\s*',raw,re.I):ce=[float(re.search(r'\d+(?:\.\d+)?',raw).group())];unit='eV'
        sid=m.get('SOURCE_RECORD_ID',m.get('SPECTRUMID',str(i)))
        rec=dict(spectrum_id='R10S_'+stable(sid+m.get('SPLASH',''))[:24],ms2_mzs=xy[:,0].tolist(),
            ms2_normalized_intensities=(xy[:,1]/xy[:,1].max()).tolist(),base_peak_intensity=float(xy[:,1].max()),adduct=ad,
            ionization_mode='negative' if ad=='[M-H]-' else 'positive',instrument_type=m.get('SOURCE_INSTRUMENT',''),
            precursor_mz=prec,collision_energy_orig=raw,collision_energy_ev=ce,collision_energy_orig_units=unit)
        info=dict(record_id=sid,splash=m.get('SPLASH',''),usi=m.get('USI',''),adduct_source=ad_source,source='GNPS',clean_peaks=int(keep.sum()))
        eligible[k].append((rec,info,prop))
        if (i+1)%100000==0:log(f'records={i+1} candidate_identities={len(eligible)}')
    log(f'raw new identities={len(eligible)} MSG identities={len(msg)}')
    pool={k:v for k,v in eligible.items() if k not in msg}
    old=json.loads((ROOT/'experiments/r6_multiview_transfer_gpu/upload/panel.json').read_text())
    old_scaffolds={r['scaffold'] for r in old if r['split']=='train'};old_formulas={r['formula'] for r in old if r['split']=='train'}
    picked=[];totals={}
    for split,target in (('calibration',128),('confirmation',384)):
        subset=[k for k,v in pool.items() if ('calibration' if int(stable('split:'+v[0][2]['scaffold'])[:8],16)%4==0 else 'confirmation')==split]
        subset.sort(key=lambda k:stable('sample:'+k));totals[split]=len(subset)
        for k in subset[:target]:picked.append((split,k))
    counts.update({'eligible_identity_after_MSG_exclusion':len(pool),'calibration_available':totals['calibration'],'confirmation_available':totals['confirmation']})
    assert totals['calibration']>=64 and totals['confirmation']>=128,dict(counts)
    rows=[];truth=[]
    for split,k in picked:
        values=sorted(pool[k],key=lambda x:(-x[1]['clean_peaks'],stable(x[0]['spectrum_id'])))
        # Up to 12 views, unique after measurement normalization; no label-based view selection.
        seen=set();selected=[]
        for rec,info,prop in values:
            sig=hashlib.sha256(json.dumps({q:rec[q] for q in ('ms2_mzs','ms2_normalized_intensities','adduct','precursor_mz','collision_energy_ev')},sort_keys=True).encode()).hexdigest()
            if sig not in seen:selected.append((rec,info));seen.add(sig)
            if len(selected)==12:break
        mid='R10Q_'+stable('opaque-id:'+k)[:20]
        for rec,info in selected:rows.append(dict(molecule_id=mid,**rec))
        prop=values[0][2]
        truth.append(dict(molecule_id=mid,split=split,**prop,records=[x[1] for x in selected],new_r8_scaffold=prop['scaffold'] not in old_scaffolds,new_r8_formula=prop['formula'] not in old_formulas))
    truth.sort(key=lambda r:r['molecule_id']);order={r['molecule_id']:i for i,r in enumerate(truth)};rows.sort(key=lambda r:(order[r['molecule_id']],r['spectrum_id']))
    schema=pq.ParquetFile(ROOT/'data/test.parquet').schema_arrow.remove_metadata()
    pq.write_table(pa.Table.from_pylist(rows,schema=schema),UP/'queries.parquet')
    (UP/'labels.json').write_text(json.dumps(truth,indent=2),encoding='utf-8')
    (UP/'sample.csv').write_text('molecule_id,smiles\n'+''.join(r['molecule_id']+',C\n' for r in truth),encoding='utf-8')
    assert not {r['key'] for r in truth}&excluded and not {r['key'] for r in truth}&msg
    assert not {r['scaffold'] for r in truth if r['split']=='calibration'}&{r['scaffold'] for r in truth if r['split']=='confirmation'}
    manifest=dict(status='FROZEN',counts=dict(counts),selected=dict(collections.Counter(r['split'] for r in truth)),spectra=len(rows),
        excluded_official_and_neural_identities=len(excluded),excluded_MSG_identities=len(msg),source_url='https://zenodo.org/records/20042904',license='CC-BY-4.0',creator='Luca Cappelletti',
        source_sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),files={n:hashlib.sha256((UP/n).read_bytes()).hexdigest() for n in ('queries.parquet','labels.json','sample.csv')},
        selection='hash sample; calibration/confirmation scaffold-disjoint; supported neutral structures 150..750 Da and <=65 bonds; explicit adduct only; no precursor error or target retrieval filter',
        limitations=['External GNPS assay, not hidden timsTOF distribution','All official train and neural manifest identities excluded; unknown provenance of any unlisted public pretraining cannot be guaranteed','MassSpecGym identities excluded for records in this release; not a proof of exclusion from every simulator training version'],elapsed_seconds=time.monotonic()-START)
    (UP/'panel_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');log(json.dumps(manifest))
if __name__=='__main__':main()
