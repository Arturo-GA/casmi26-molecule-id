"""Formula-only hypotheses from candidate element bounds, no identity lookup."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import itertools,json,re,sys
from pathlib import Path
import numpy as np
mass={'C':12.,'H':1.00782503223,'N':14.00307400443,'O':15.99491461957,'F':18.99840316273,'Cl':34.968852682,'Br':78.9183376,'S':31.9720711744,'P':30.97376199842}
E=.0005485799
cases=json.loads((Path(__file__).resolve().parent/'phase_A_cases.json').read_text(encoding='utf-8'))
c=next(c for c in cases if c['case_id']==sys.argv[1]);vi=int(sys.argv[2])-1;v=c['views'][vi]
for f in sorted(set(m['formula'] for m in c['candidates'])):
    bound={el:int(n or 1) for el,n in re.findall(r'([A-Z][a-z]*)(\d*)',f)};els=list(bound);bound['H']+=1
    possibilities=np.array(list(itertools.product(*(range(bound[e]+1) for e in els))),dtype=np.int16)
    masses=possibilities@np.array([mass[e] for e in els])+(-E if v['adduct'].endswith('+') else E)
    print(f)
    for p in v['peaks'][:12]:
        err=masses-p['mz'];ix=np.flatnonzero(abs(err)<.003)
        ix=sorted(ix,key=lambda j:abs(err[j]))[:3]
        forms=[''.join(e+(str(n) if n!=1 else '') for e,n in zip(els,possibilities[j]) if n)+f' ({err[j]*1000:+.2f}mDa)' for j in ix]
        if forms:print(p['mz'],forms)
