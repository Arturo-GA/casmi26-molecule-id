from itertools import combinations
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
# aryl fragments with attachment written last as open bond to '*'
aryls = {
 'a_2OH4yl_benzoic': 'OC(=O)c1ccc(*)cc1O',   # 2-hydroxy-4-(X)benzoic acid (salicylic, X para to COOH)
 'b_2OH5yl_benzoic': 'OC(=O)c1cc(*)ccc1O',   # 2-hydroxy-5-(X)benzoic acid (X para to OH)
 'c_2OH3yl_benzoic': 'OC(=O)c1cccc(*)c1O',   # 2-hydroxy-3-(X)
 'f_2OH6yl_benzoic': 'OC(=O)c1c(O)cccc1*',   # 2-hydroxy-6-(X)
 'g_3OH4yl_benzoic': 'OC(=O)c1ccc(*)c(O)c1', # 3-hydroxy-4-(X)
 'i_4OH3yl_benzoic': 'OC(=O)c1ccc(O)c(*)c1', # 4-hydroxy-3-(X)
 'h_3OH5yl_benzoic': 'OC(=O)c1cc(O)cc(*)c1', # 3-hydroxy-5-(X)
}
def indole(fpos, cn=3):
    # N1-attached indole; positions 2,3 then 4..7
    p = {k:('c(F)' if k in fpos else 'c') for k in (4,5,6,7)}
    c2 = 'c(C#N)' if cn==2 else 'c'
    c3 = 'c(C#N)' if cn==3 else 'c'
    return f'n9{c2}{c3}c8{p[4]}{p[5]}{p[6]}{p[7]}c89'
def indolizine(fpos):
    # 3-attached indolizine-1-carbonitrile: C3(attach) N4 C5 C6 C7 C8 C8a C1(CN) C2
    p = {k:('c(F)' if k in fpos else 'c') for k in (5,6,7,8)}
    return f'c9cc(C#N)c8{p[8]}{p[7]}{p[6]}{p[5]}n98'
out=[]
for ar,arsm in aryls.items():
    for fp in combinations((4,5,6,7),2):
        for cn in (3,2):
            smi = arsm.replace('*','') 
            # build by attaching: replace '*' with ring smiles via bond
            s = arsm.replace('*', '('+indole(fp,cn)+')') if '(*)' not in arsm else arsm.replace('(*)','('+indole(fp,cn)+')')
            out.append((f'indole_cn{cn}_F{fp[0]}{fp[1]}_{ar}', s))
    for fp in combinations((5,6,7,8),2):
        s = arsm.replace('(*)','('+indolizine(fp)+')') if '(*)' in arsm else arsm.replace('*','('+indolizine(fp)+')')
        out.append((f'indolizine_F{fp[0]}{fp[1]}_{ar}', s))
ok=[]
for name,s in out:
    m=Chem.MolFromSmiles(s)
    if m is None:
        print('BAD',name,s); continue
    f=CalcMolFormula(m)
    if f!='C16H8F2N2O3': print('FORMULA',name,f); continue
    ok.append((name,Chem.MolToSmiles(m)))
print(len(ok))
with open(r'C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K23/gen_all.tsv','w') as fh:
    for n,s in ok: fh.write(f'{n}\t{s}\n')
for n,s in ok[:5]: print(n,s)
