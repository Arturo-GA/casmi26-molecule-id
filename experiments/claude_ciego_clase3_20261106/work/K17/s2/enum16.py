import itertools, pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
pc = pd.read_csv('../pubchem_C10H13ClN4O2.csv')
def key14(smi):
    m = Chem.MolFromSmiles(smi)
    from rdkit.Chem.MolStandardize import rdMolStandardize
    t = rdMolStandardize.TautomerEnumerator().Canonicalize(m)
    return Chem.MolToInchiKey(t)[:14]
pckeys = {}
for _,r in pc.iterrows():
    try:
        m = Chem.MolFromSmiles(r['SMILES']); fr = max(Chem.GetMolFrags(m, asMols=True), key=lambda x:x.GetNumHeavyAtoms())
        pckeys[key14(Chem.MolToSmiles(fr))] = (r['CID'], r['PatentCount'], r['LiteratureCount'])
    except Exception as e: pass
# ring positions 1..6, position 1 bears CH=N-N=C(N)N
seen = {}
for pos in itertools.combinations([2,3,4,5,6],3):
    for clpos in pos:
        sub = {p:('Cl' if p==clpos else 'OC') for p in pos}
        atoms = []
        smi = 'NC(N)=NN=Cc1'
        parts=[]
        for p in [2,3,4,5,6]:
            if p in sub: parts.append('c(%s)' % sub[p])
            else: parts.append('c')
        smi += ''.join(parts) + '1'
        m = Chem.MolFromSmiles(smi)
        can = Chem.MolToSmiles(m)
        if can in seen: continue
        ome = sorted([p for p in pos if p!=clpos])
        # normalise numbering (mirror) to lowest locants for name
        def name(cl, om):
            a = (cl, tuple(om)); b = (8-cl if cl!=4 else 4, tuple(sorted(8-x if x!=4 else 4 for x in om)))
            # mirror map 2<->6,3<->5
            mp = {2:6,3:5,4:4,5:3,6:2}
            b = (mp[cl], tuple(sorted(mp[x] for x in om)))
            best = min([a,b], key=lambda t: (sorted([t[0]]+list(t[1])), t[0]))
            return '%d-chloro-%d,%d-dimethoxy' % (best[0], best[1][0], best[1][1])
        mp = {2:6,3:5,4:4,5:3,6:2}
        orthoCl = clpos in (2,6)
        orthoOMe = any(p in (2,6) for p in ome)
        d = abs(ome[0]-ome[1])
        rel = {1:'orto(veratrol)',2:'meta',3:'para',4:'meta'}[d]
        if set(ome)=={2,6}: rel='meta'
        k = key14(can)
        seen[can] = dict(name=name(clpos, ome), smiles=can, orthoCl=orthoCl, orthoOMe=orthoOMe, OMe_rel=rel, key=k,
                         pubchem=pckeys.get(k), formula=CalcMolFormula(m), mass=round(ExactMolWt(m),5))
df = pd.DataFrame(seen.values())
print(len(df))
print(df.sort_values(['orthoCl','pubchem'], ascending=[False, False], key=lambda s: s.map(lambda v: v is not None) if s.name=='pubchem' else s).to_string())
df.to_csv('isomers16.csv', index=False)
