"""Aggregate availability audit; no model scores, predictions or success filters."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import collections,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem,RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];R10=ROOT/'experiments/r10_r8_confirmation_0479_gpu';START=time.monotonic()
spec=importlib.util.spec_from_file_location('r10_records',R10/'prepare_panel.py');legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
sys.path.insert(0,str(ROOT));from tools.metric_key import metric_key
pa.set_cpu_count(1);RDLogger.DisableLog('rdApp.*')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def h(s):return hashlib.sha256(('R21-confirmation-20261102:'+s).encode()).hexdigest()
def main():
    assert not (HERE/'sealed/external_reservoir.json').exists()
    official=pq.read_table(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',use_threads=False).to_pydict();known=dict(zip(official['normalized_smiles'],official['metric_key']));excluded=set(known.values())
    neural=pq.read_table(R10/'cache/public_neural/molecules.parquet',use_threads=False).to_pydict();known.update(zip(neural['smiles'],neural['key']));excluded.update(neural['key']);excluded.update(read(R10/'cache/msg_excluded_keys.json'))
    old=[];pins={}
    for p in [R10/'upload/labels.json',*(ROOT/f'experiments/{name}/sealed/answer_key.json' for name in ['r16_blind_expert20','r17_blind_replication20','r18_rare_elements_blind30','r20_individual_blind200']),*(ROOT/f'experiments/r19_mixed_blind200/sealed/{s}_answers.json' for s in ['development','confirmation']),ROOT/'experiments/r6_multiview_transfer_gpu/upload/panel.json',ROOT/'experiments/r13_molecular_families_local_gpu/upload/panel.json']:
        if not p.exists():continue
        x=read(p);old.extend(x if isinstance(x,list) else x.values());pins[str(p.relative_to(ROOT))]=sha(p)
    old_keys={r['key'] for r in old if 'key' in r};old_scaf={r['scaffold'] for r in old if 'scaffold' in r};old_formula={r['formula'] for r in old if 'formula' in r};excluded.update(old_keys)
    source=next((R10/'cache').glob('*.mgf.zst'));assert sha(source)=='aee5a595960ef1284fe9977b6560a1ff771c07bb28c4a8e2e2ef47020b35724e'
    structure={};pool=collections.defaultdict(list);counts=collections.Counter()
    for ri,(meta,peaks) in enumerate(legacy.records(source)):
        counts['records']+=1
        if meta.get('SOURCE_DATASET')!='GNPS':continue
        sm=meta.get('SMILES','')
        if sm not in structure:
            key=known.get(sm);mol=None;prop=None
            if key is None:
                mol=Chem.MolFromSmiles(sm)
                if mol is not None:
                    nostereo=Chem.Mol(mol);Chem.RemoveStereochemistry(nostereo);key=known.get(Chem.MolToSmiles(nostereo))
            if key is None and mol is not None and len(Chem.GetMolFrags(mol))==1 and Chem.GetFormalCharge(mol)==0 and 8<=mol.GetNumHeavyAtoms()<=55 and mol.GetNumBonds()<=65 and 150<=rdMolDescriptors.CalcExactMolWt(mol)<=750:key=metric_key(sm)
            if key and key not in excluded:
                if mol is None:mol=Chem.MolFromSmiles(sm)
                if mol is not None and len(Chem.GetMolFrags(mol))==1 and Chem.GetFormalCharge(mol)==0 and 8<=mol.GetNumHeavyAtoms()<=55 and mol.GetNumBonds()<=65 and 150<=rdMolDescriptors.CalcExactMolWt(mol)<=750:
                    scaf=MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or 'ACYCLIC';formula=rdMolDescriptors.CalcMolFormula(mol)
                    prop=dict(key=key,smiles=sm,formula=formula,scaffold=scaf,mass=rdMolDescriptors.CalcExactMolWt(mol),scaffold_new=scaf not in old_scaf,formula_new=formula not in old_formula)
            structure[sm]=(key,prop)
        key,prop=structure[sm]
        if prop is None:continue
        if 'NIST' in '|'.join(meta.values()).upper():counts['nist_provenance_rejected']+=1;continue
        ad,adsource=legacy.adduct(meta)
        if ad is None:continue
        try:prec=float(meta['PEPMASS'].split()[0]);charge=meta.get('CHARGE','').replace('+','')
        except (ValueError,KeyError):continue
        if charge not in ('1','-1') or not np.isfinite(prec) or not 100<prec<1200:continue
        xy=np.asarray(peaks,float)
        if xy.ndim!=2 or len(xy)<5:continue
        keep=np.isfinite(xy).all(1)&(xy[:,0]>10)&(xy[:,0]<prec-1.5)&(xy[:,1]>0)
        if keep.sum()<5:continue
        sid=meta.get('SOURCE_RECORD_ID',meta.get('SPECTRUMID',str(ri)));raw=meta.get('COLLISIONENERGY',meta.get('COLLISION_ENERGY',''));ce=[];unit=''
        import re
        if re.fullmatch(r'\s*\d+(?:\.\d+)?\s*eV\s*',raw,re.I):ce=[float(re.search(r'\d+(?:\.\d+)?',raw).group())];unit='eV'
        rec=dict(spectrum_id='R21S_'+h(sid+meta.get('SPLASH',''))[:24],ms2_mzs=xy[:,0].tolist(),ms2_normalized_intensities=(xy[:,1]/xy[:,1].max()).tolist(),base_peak_intensity=float(xy[:,1].max()),adduct=ad,ionization_mode='negative' if ad=='[M-H]-' else 'positive',instrument_type=meta.get('SOURCE_INSTRUMENT',''),precursor_mz=prec,collision_energy_orig=raw,collision_energy_ev=ce,collision_energy_orig_units=unit)
        pool[key].append(dict(record=rec,provenance=dict(record_id=sid,splash=meta.get('SPLASH',''),source='GNPS',adduct_source=adsource,clean_peaks=int(keep.sum())),properties=prop))
        if (ri+1)%100000==0:print('SURVEY',ri+1,'eligible',len(pool),flush=True)
    summary=dict(status='AGGREGATE_SURVEY',utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),counts=dict(counts),identity_new=len(pool),scaffold_new=sum(v[0]['properties']['scaffold_new'] for v in pool.values()),formula_and_scaffold_new=sum(v[0]['properties']['scaffold_new'] and v[0]['properties']['formula_new'] for v in pool.values()),new_scaffold_groups=len({v[0]['properties']['scaffold'] for v in pool.values() if v[0]['properties']['scaffold_new']}),prior_query_keys=len(old_keys),known_or_excluded_keys=len(excluded),source_sha256=sha(source),exclusion_pins=pins,selection_by_predictions=False,seconds=time.monotonic()-START)
    save(HERE/'sealed/external_reservoir.json',pool);summary['reservoir_sha256']=sha(HERE/'sealed/external_reservoir.json');save(HERE/'survey.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='exclusion_pins'},indent=2),flush=True)
if __name__=='__main__':main()
