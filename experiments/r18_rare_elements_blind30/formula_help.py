"""Blind formula hypotheses; RDKit isotope masses, rare elements and adduct bounds.
Enumeration is a composition bound, NOT a validated chemical mechanism.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import ctypes,itertools,json,math,re,sys
from pathlib import Path
import numpy as np
from rdkit import Chem
ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
HERE=Path(__file__).resolve().parent;table=Chem.GetPeriodicTable();E=.0005485799
cases=json.loads((HERE/'phase_A_cases.json').read_text(encoding='utf-8'))
c=next(c for c in cases if c['case_id']==sys.argv[1]);vi=int(sys.argv[2])-1;v=c['views'][vi]
print('Formulas are composition-only hypotheses; adduct atoms may be retained. No true formula read.')
for formula in sorted(set(m['formula'] for m in c['candidates'])):
    bound={el:int(n or 1) for el,n in re.findall(r'([A-Z][a-z]*)(\d*)',formula)}
    bound['H']=bound.get('H',0)+1
    if v['adduct']=='[M+Na]+':bound['Na']=bound.get('Na',0)+1
    if v['adduct']=='[M+NH4]+':bound['N']=bound.get('N',0)+1;bound['H']+=3
    els=list(bound);count=math.prod(bound[e]+1 for e in els)
    print(formula)
    if count>4000000:print('Skipped broad enumeration:',count,'compositions');continue
    possibilities=np.array(list(itertools.product(*(range(bound[e]+1) for e in els))),dtype=np.int16)
    masses=possibilities@np.array([table.GetMostCommonIsotopeMass(e) for e in els])+(-E if v['adduct'].endswith('+') else E)
    for p in v['peaks'][:12]:
        err=masses-p['mz'];ix=sorted(np.flatnonzero(abs(err)<.003),key=lambda j:abs(err[j]))[:3]
        forms=[''.join(el+(str(int(n)) if n!=1 else '') for el,n in zip(els,possibilities[j]) if n)+f' ({err[j]*1000:+.2f}mDa)' for j in ix]
        if forms:print(p['mz'],forms)
