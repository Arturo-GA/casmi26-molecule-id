import csv, sys
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
rows=list(csv.DictReader(open(sys.argv[1],encoding='utf-8')))
def num(x):
    try: return float(x)
    except: return 0.0
P = {
 'thiophene': Chem.MolFromSmarts('c1ccsc1'),
 'th_sp3C': Chem.MolFromSmarts('[CX4;!$([CH3])]-[c;$(c1sccc1),$(c1cscc1)]'),
 'th_CH_N': Chem.MolFromSmarts('[CX4;H1,H2](-[c;$(c1sccc1),$(c1cscc1)])[#7]'),
 'th_CH2': Chem.MolFromSmarts('[CH2](-[c;$(c1sccc1),$(c1cscc1)])'),
 'carbonyl': Chem.MolFromSmarts('[CX3]=O'),
 'amideCO': Chem.MolFromSmarts('[NX3][CX3]=O'),
 'alphaN_CO': Chem.MolFromSmarts('[NX3;!$(N-C=O)][CX4][CX3](=O)[NX3]'),
 'OH': Chem.MolFromSmarts('[OX2H]'),
 'nitrile': Chem.MolFromSmarts('C#N'),
 'NCCN': Chem.MolFromSmarts('[NX3][CH2][CH2][NX3]'),
 'thenoyl': Chem.MolFromSmarts('O=C-[c;$(c1sccc1),$(c1cscc1)]'),
 'N_thienyl': Chem.MolFromSmarts('[#7]-[c;$(c1sccc1),$(c1cscc1)]'),
}
out=[]
for r in rows:
    m=Chem.MolFromSmiles(r['SMILES'])
    if m is None: continue
    f={k:m.HasSubstructMatch(p) for k,p in P.items()}
    out.append((r,f))
n0=len(out)
print('total',n0)
step=[('thiophene',True),('OH',False),('nitrile',False),('thenoyl',False),('carbonyl',True),('th_sp3C',True)]
cur=out
for k,v in step:
    cur=[(r,f) for r,f in cur if f[k]==v]
    print(f'after {k}=={v}: {len(cur)}')
cur.sort(key=lambda x:(-num(x[0]['pop']),-num(x[0]['frag'])))
for r,f in cur:
    flags=','.join(k for k in ('th_CH_N','th_CH2','amideCO','alphaN_CO','NCCN','N_thienyl') if f[k])
    print(r['CID'],r['pop'],round(num(r['frag']),3),r['SMILES'],r['Title'][:50],flags)
