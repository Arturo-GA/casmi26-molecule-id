"""On-demand composition hypotheses for peaks, never a true formula/identity lookup."""
from common import *
from exact_formula import composition,heavy_table,HM,EM,PT
mid=sys.argv[1];vi=int(sys.argv[2])-1;ids=sys.argv[3:];case=read(HERE/'dossiers'/f'{mid}.json');view=case['views'][vi]
print(mid,view['view'],view['adduct'],'composition-only hypotheses; no connectivity proof')
seen=set()
for c in case['candidates']:
    if c['candidate_id'] not in ids:continue
    comp=composition(c['smiles']);key=(comp,view['adduct'])
    if key in seen:continue
    seen.add(key);table,why=heavy_table(*key)
    if why:print(c['candidate_id'],why);continue
    counts=dict(comp);ad=view['adduct']
    if ad=='[M+H]+':counts['H']=counts.get('H',0)+1
    elif ad=='[M-H]-':counts['H']=counts.get('H',0)-1
    elif ad=='[M+Na]+':counts['Na']=counts.get('Na',0)+1
    else:counts['N']=counts.get('N',0)+1;counts['H']=counts.get('H',0)+4
    heavy=[(el,num) for el,num in sorted(counts.items()) if el!='H'];masses,nh,electron=table
    print('FORMULA',c['formula'],'candidate',c['candidate_id'])
    for p in view['peaks'][:12]:
        hh=np.clip(np.rint((p['mz']-electron-masses)/HM),0,nh).astype(int);delta=masses+hh*HM+electron-p['mz'];ix=np.flatnonzero(abs(delta)<.003);ix=sorted(ix,key=lambda i:abs(delta[i]))[:3];out=[]
        for i in ix:
            nums=np.unravel_index(int(i),tuple(n+1 for el,n in heavy));parts={el:int(n) for (el,_),n in zip(heavy,nums) if n};parts['H']=int(hh[i])
            formula=''.join(el+(str(n) if n!=1 else '') for el,n in sorted(parts.items()) if n)
            out.append(formula+f'({delta[i]*1000:+.2f}mDa)')
        print(p['mz'],p['intensity'],';'.join(out) or 'NO_MATCH_3mDa')
