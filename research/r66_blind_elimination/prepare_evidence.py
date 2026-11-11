"""Query-only evidence. No labels, base predictions, or private curator files."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[n]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import json,hashlib,sys,re,collections
import numpy as np
import pandas as pd
import pyarrow as pa
from rdkit import Chem,RDLogger
from rdkit.Chem import rdMolDescriptors as D
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/r1_energy_isomers'))
import fragment_engine as fe
assert fe.HAVE_NUMBA,'No slow fallback allowed'
def save(p,o):p.write_text(json.dumps(o,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
table_path=ROOT/'experiments/r35_open_retrieval/catalogue/representations.parquet'
table=pd.read_parquet(table_path,columns=['smiles','key','mass'])
dossiers=json.loads((HERE/'BLIND_DOSSIERS.json').read_text())
H=1.00782503223;E=.000548579909065;P=H-E
shifts={'[M+H]+':P,'[M-H]-':-P,'[M+K]+':38.9637064864-E,'[M+CH2O2-H]-':12+2*H+2*15.99491461957-P}
allout=[]
for case in dossiers['cases']:
    cid=case['case_id'];specs=case['spectra'];mass=table.mass.to_numpy()
    neutral=np.array([s['precursor_mz']-shifts[s['adduct']] for s in specs]);prec=np.array([s['precursor_mz'] for s in specs])
    err=np.min(abs(mass[:,None]-neutral[None,:])/prec[None,:]*1e6,axis=1)
    ix=np.flatnonzero(err<=20);selected=table.iloc[ix].copy();selected['ppm']=err[ix]
    summary=[];frag_specs=[]
    for s in specs:
        mz=np.array(s['ms2_mzs']);it=np.array(s['ms2_normalized_intensities'])
        assert len(mz)==len(it) and np.isfinite(mz).all() and np.isfinite(it).all()
        order=np.argsort(-it,kind='stable')[:18]
        summary.append(dict(spectrum_id=s['spectrum_id'],adduct=s['adduct'],precursor=s['precursor_mz'],ce=s['collision_energy_ev'],peaks=[[round(float(mz[k]),5),round(float(it[k]),4)] for k in order]))
        # Do not count pooled stepped spectra again when individual energies exist.
        if len(s['collision_energy_ev'])>1 and any(len(t['collision_energy_ev'])==1 and t['adduct']==s['adduct'] for t in specs):continue
        keep=(it>=.01)&(mz<s['precursor_mz']-1)
        frag_specs.append(dict(mz=mz[keep],it=it[keep],adduct=s['adduct'],prec=s['precursor_mz'],mode=1 if s['ionization_mode']=='positive' else -1))
    fs=fe.score_molecule(frag_specs,selected.smiles.tolist(),cache={})
    rows=[]
    for j,row in enumerate(selected.itertuples()):
        mol=Chem.MolFromSmiles(row.smiles); assert mol
        atoms=collections.Counter(a.GetSymbol() for a in mol.GetAtoms())
        rows.append(dict(key=row.key,smiles=row.smiles,mass=row.mass,ppm=row.ppm,formula=D.CalcMolFormula(mol),frag_score=fs[j] if fs[j] is not None else -1,atoms=dict(atoms)))
    rows.sort(key=lambda r:(-r['frag_score'],r['ppm'],r['key'],r['smiles']))
    seen=set();unique=[]
    for r in rows:
        if r['key'] not in seen:seen.add(r['key']);unique.append(r)
    for i,r in enumerate(unique):r['candidate_id']=f'C{i+1:03d}'
    out=dict(case_id=cid,neutral_mass_estimates=neutral.tolist(),window20_representations=len(ix),window20_identities=len(unique),window30_representations=int((err<=30).sum()),formulas=dict(collections.Counter(r['formula'] for r in unique)),spectra_summary=summary,candidates=unique,mass_only_top25=[r['candidate_id'] for r in sorted(unique,key=lambda r:(r['ppm'],r['key']))[:25]],fragment_only_top25=[r['candidate_id'] for r in unique[:25]])
    save(HRE:=HERE/f'{cid}_evidence.json',out)
    allout.append(dict(case_id=cid,n_candidates=len(unique),neutral_mass=neutral.tolist(),formulas=out['formulas']))
    print(cid,len(unique),out['formulas'],flush=True)
save(HERE/'EVIDENCE_MANIFEST.json',dict(cases=allout,inputs={str(p.relative_to(ROOT)):sha(p) for p in (table_path,HERE/'BLIND_DOSSIERS.json',Path(fe.__file__),Path(__file__))},no_labels=True,scorer='existing R1 two-cut heuristic; assistant aid, not manual deductions',score_notes='>=1% peaks below precursor-1; separate energy views, no pooled duplicates; no fit'))
