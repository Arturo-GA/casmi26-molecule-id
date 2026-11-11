import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import json,re,itertools
from pathlib import Path
import numpy as np
from rdkit import Chem
p=Path(__file__).resolve().parent;pt=Chem.GetPeriodicTable();electron=.000548579909065
out=[]
for case in json.loads((p/'BLIND_DOSSIERS.json').read_text())['cases']:
 d=json.loads((p/(case['case_id']+'_evidence.json')).read_text());ff=list(d['formulas']);known={}
 # All catalogue-compatible formula hypotheses, not answer formula.
 for formula in ff:
  counts={el:int(n or 1) for el,n in re.findall(r'([A-Z][a-z]?)([0-9]*)',formula)}
  elements=sorted(counts);ranges=[range(counts[e]+1+(1 if e=='H' else 0)) for e in elements]
  a=np.array(list(itertools.product(*ranges)),dtype=np.int16)
  masses=a@np.array([pt.GetMostCommonIsotopeMass(pt.GetAtomicNumber(e)) for e in elements])
  known[formula]=(a,masses,elements)
 rows=[]
 for s in d['spectra_summary']:
  sign=-1 if s['adduct'].endswith('-') else 1
  for mz,intensity in s['peaks'][:10]:
   hit={}
   for formula,(a,masses,els) in known.items():
    err=abs(masses-sign*electron-mz); ix=np.flatnonzero(err<=max(.001,mz*10e-6))
    for i in ix:
     f=''.join(e+(str(n) if n!=1 else '') for e,n in zip(els,a[i]) if n)
     hit[f]=min(float(err[i]),hit.get(f,100))
   rows.append(dict(spectrum=s['spectrum_id'],adduct=s['adduct'],ce=s['ce'],mz=mz,intensity=intensity,ion_formula_hypotheses=sorted(hit.items(),key=lambda x:x[1])[:8]))
 out.append(dict(case_id=case['case_id'],ions=rows))
(p/'ION_ANNOTATIONS.json').write_text(json.dumps(out,indent=2)+'\n')
for d in out:
 print(d['case_id'])
 seen=set()
 for r in d['ions']:
  k=round(r['mz'],2)
  if k in seen:continue
  seen.add(k);print(r['adduct'],r['mz'],r['ion_formula_hypotheses'][:3])
  if len(seen)>=12:break
