import csv, json, random, os
from functools import lru_cache
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*'); TE=rdMolStandardize.TautomerEnumerator()
@lru_cache(None)
def keys(s):
    m=Chem.MolFromSmiles(s)
    if m is None: return ()
    o=set()
    try:o.add(Chem.MolToInchiKey(m)[:14])
    except:pass
    try:o.add(Chem.MolToInchiKey(TE.Canonicalize(m))[:14])
    except:pass
    return tuple(o)
def load(p): return {r['molecule_id']:[x for x in r['smiles'].split(';') if x][:25] for r in csv.DictReader(open(p))}
def rr(l,t):
    for i,s in enumerate(l):
        if t&set(keys(s)): return 1/(i+1)
    return 0.
B='/home/user/casmi26-molecule-id/experiments/sesion_20261208/'
panels={'rypar':(B+'exp03/base531/results',B+'exp03/panel/labels.json'),'ciead':(B+'exp03/base531/ciead/results',B+'exp03/panel/ciead/labels.json'),'myco':(B+'exp07/base531/results',B+'exp07/myco_panel/labels.json')}
stages={'e160':('submission_pre_e160','submission_pre_strat'),'STRAT':('submission_pre_strat','replay_before_rank1'),'C2':('replay_before_rank1','baseline_submission'),'STRAT+C2':('submission_pre_strat','baseline_submission'),'APRIOR+UNIQ':('submission_pre_aprior','submission_pre_npx'),'VT+agree':('submission_before_vt','submission_pre_overlay')}
for st,(a,b) in stages.items():
    d=[]; g=l=0
    for pn,(rd,lp) in panels.items():
        labs=json.load(open(lp)); A=load(os.path.join(rd,a+'.csv')); Bb=load(os.path.join(rd,b+'.csv'))
        for L in labs:
            t=set([L.get('key'),L.get('truth_metric_key')])-{None}
            if L.get('smiles'): t|=set(keys(L['smiles']))
            m=L['molecule_id']; ra=rr(A.get(m,[]),t); rb=rr(Bb.get(m,[]),t); d.append(rb-ra)
            g+= rb==1 and ra!=1; l+= ra==1 and rb!=1
    n=len(d); mu=sum(d)/n; random.seed(0)
    bs=sorted(sum(random.choice(d) for _ in range(n))/n for _ in range(2000))
    print(f"{st:12s} n={n} dMRR={mu:+.4f} IC95[{bs[50]:+.4f},{bs[1949]:+.4f}] top1 +{g}/-{l} changed={sum(x!=0 for x in d)}")
