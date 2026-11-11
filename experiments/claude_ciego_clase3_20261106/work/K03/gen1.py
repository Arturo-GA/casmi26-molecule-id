from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
C = {}
glu = 'NC(CCC(=O)O)C(=O)O'
# Family 1: acyl-AA-Glu / acyl-Glu-AA with C37H62N2O6
acids = {
 'C23:0': 'CCCCCCCCCCCCCCCCCCCCCCC(=O)',
 'C26:4': 'CCCCCC=CCC=CCC=CCC=CCCCCCCCCCC(=O)',
 'C21:4': 'CCCCCC=CCC=CCC=CCC=CCCCCCC(=O)',
 'C20:4': 'CCCCCC=CCC=CCC=CCC=CCCC(=O)',
 'C22:4': 'CCCCCC=CCC=CCC=CCC=CCCCCC(=O)',
 'C18:1': 'CCCCCCCCC=CCCCCCCC(=O)',
 'C18:0': 'CCCCCCCCCCCCCCCCCC(=O)',
}
C['tricosanoyl-Phe-Glu'] = acids['C23:0'] + 'NC(Cc1ccccc1)C(=O)NC(CCC(=O)O)C(=O)O'
C['tricosanoyl-Glu-Phe'] = acids['C23:0'] + 'NC(CCC(=O)O)C(=O)NC(Cc1ccccc1)C(=O)O'
C['tricosanoyl-gGlu-Phe'] = acids['C23:0'] + 'NC(CCC(=O)NC(Cc1ccccc1)C(=O)O)C(=O)O'
C['C26:4-Leu-Glu'] = acids['C26:4'] + 'NC(CC(C)C)C(=O)NC(CCC(=O)O)C(=O)O'
C['C26:4-Glu-Leu'] = acids['C26:4'] + 'NC(CCC(=O)O)C(=O)NC(CC(C)C)C(=O)O'
C['C26:4-gGlu-Leu'] = acids['C26:4'] + 'NC(CCC(=O)NC(CC(C)C)C(=O)O)C(=O)O'
# Family 2: N-[3-(acylamino)acyl]-Glu (beta-amino acid)
C['3-(arachidonoylamino)dodecanoyl-Glu'] = 'CCCCCCCCCC(CC(=O)NC(CCC(=O)O)C(=O)O)NC(=O)CCCC=CCC=CCC=CCC=CCCCCC'
C['3-(adrenoylamino)decanoyl-Glu'] = 'CCCCCCCC(CC(=O)NC(CCC(=O)O)C(=O)O)NC(=O)CCCCCC=CCC=CCC=CCC=CCCCCC'
C['3-(stearidonoylamino)tetradecanoyl-Glu'] = 'CCCCCCCCCCCC(CC(=O)NC(CCC(=O)O)C(=O)O)NC(=O)CCCCC=CCC=CCC=CCC=CCC'
# Family 3: 7-(acylamino) acyl / omega-amino linker
C['6-(N-oleoyl-phenethyl...)'] = 'CCCCCCCCC=CCCCCCCCC(=O)NC(Cc1ccccc1)CCCCCC(=O)NC(CCC(=O)O)C(=O)O'
# Family 4: N-oleyl-Tyr-N(pentyl)Glu and variants (tertiary amide)
C['N-oleyl-Tyr-N(pentyl)Glu'] = 'CCCCCCCCC=CCCCCCCCCNC(Cc1ccc(O)cc1)C(=O)N(CCCCC)C(CCC(=O)O)C(=O)O'
C['N-oleyl-Tyr-Glu-gamma-pentyl'] = 'CCCCCCCCC=CCCCCCCCCNC(Cc1ccc(O)cc1)C(=O)NC(CCC(=O)OCCCCC)C(=O)O'
C['N-oleyl-N-pentyl-Tyr-Glu'] = 'CCCCCCCCC=CCCCCCCCCN(CCCCC)C(Cc1ccc(O)cc1)C(=O)NC(CCC(=O)O)C(=O)O'
C['N-oleyl-N-isopentyl-Tyr-Glu'] = 'CCCCCCCCC=CCCCCCCCCN(CCC(C)C)C(Cc1ccc(O)cc1)C(=O)NC(CCC(=O)O)C(=O)O'
C['N-oleyl-N-(pentan-2-yl)-Tyr-Glu'] = 'CCCCCCCCC=CCCCCCCCCN(C(C)CCC)C(Cc1ccc(O)cc1)C(=O)NC(CCC(=O)O)C(=O)O'
C['N-stearoyl-Phe-N(pentyl)Glu'] = 'CCCCCCCCCCCCCCCCCC(=O)NC(Cc1ccccc1)C(=O)N(CCCCC)C(CCC(=O)O)C(=O)O'
# Family 5: glutamine lipid with 3-acyloxy
C['GL 3-(C20:4-O)-C12:0 Gln'] = 'CCCCCCCCCC(CC(=O)NC(CCC(N)=O)C(=O)O)OC(=O)CCCC=CCC=CCC=CCC=CCCCCC'
# Family 6: N-acylputrescine-derived tertiary amine
C['adrenoyl-putrescine-N(hexanoyl)Glu'] = 'CCCCCC=CCC=CCC=CCC=CCCCCC(=O)NCCCCN(C(=O)CCCCC)C(CCC(=O)O)C(=O)O'
C['adrenoyl-putrescine-N(2-oxohexyl)Glu'] = 'CCCCCC=CCC=CCC=CCC=CCCCCC(=O)NCCCCN(CC(=O)CCCC)C(CCC(=O)O)C(=O)O'
# Family 7: N-arachidonoyl-leucinol ester / amine
C['arachidonoyl-leucinol-O-(hexanoylGlu gamma-ester)'] = 'CCCCCC=CCC=CCC=CCC=CCCC(=O)NC(CC(C)C)COC(=O)CCC(NC(=O)CCCCC)C(=O)O'
C['arachidonoyl-Leu-amide... alkylGlu'] = 'CCCCCC=CCC=CCC=CCC=CCCC(=O)NC(CC(C)C)CN(CCCCCC=O)C(CCC(=O)O)C(=O)O'
out = []
for k, s in C.items():
    m = Chem.MolFromSmiles(s)
    f = CalcMolFormula(m) if m else 'ERR'
    print(f'{f:<14} {k:<50} {s}')
    if f == 'C37H62N2O6': out.append(s)
open('cands1.txt','w').write('\n'.join(out))
print(len(out), 'ok')
