import csv
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import ExactMolWt

rows = {}
for r in csv.reader(open('cands_all.tsv'), delimiter='\t'):
    rows[(r[0], r[1])] = r[2]

order = [
 ('CDCA-3S', 'urea_DMAPacyl'), ('DCA-3S', 'urea_DMAPacyl'),
 ('CDCA-3S', 'urea_Etacyl'), ('DCA-3S', 'urea_Etacyl'),
 ('HDCA-3S', 'urea_DMAPacyl'), ('CDCA-7S', 'urea_DMAPacyl'), ('DCA-12S', 'urea_DMAPacyl'),
 ('HDCA-3S', 'urea_Etacyl'), ('CDCA-7S', 'urea_Etacyl'), ('DCA-12S', 'urea_Etacyl'),
 ('CDCA-3S', 'amideA'), ('DCA-3S', 'amideA'),
 ('CDCA-3S', 'quat'), ('DCA-3S', 'quat'),
 ('HDCA-6S', 'urea_DMAPacyl'),
 ('CDCA-3S', 'O-acylisourea'), ('DCA-3S', 'O-acylisourea'),
 ('CDCA-3S', 'bAla-DMAPA'), ('DCA-3S', 'bAla-DMAPA'),
 ('7,12-diOH-7S', 'urea_DMAPacyl'), ('7,12-diOH-12S', 'urea_DMAPacyl'),
 ('HDCA-6S', 'urea_Etacyl'), ('HDCA-3S', 'amideA'),
 ('CDCA-3S', 'LysNMe2_e'), ('DCA-3S', 'LysNMe2_e'),
]
out = []
for i, k in enumerate(order, 1):
    smi = rows[k]
    m = Chem.MolFromSmiles(smi)
    if k[1] == 'quat':  # zwitterion neutro: sulfato desprotonado
        smi = smi.replace('OS(=O)(=O)O', 'OS(=O)(=O)[O-]')
        m = Chem.MolFromSmiles(smi)
    Chem.RemoveStereochemistry(m)
    s = Chem.MolToSmiles(m)
    out.append((i, k[0], k[1], s, CalcMolFormula(m), round(ExactMolWt(m), 4)))
with open('final_smiles.txt', 'w') as fh:
    for o in out:
        fh.write(o[3] + '\n')
for o in out:
    print(*o, sep=' | ')
