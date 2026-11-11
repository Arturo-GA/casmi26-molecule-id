import csv, sys
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
W='C:/Kaggle/CASMI 2026/experiments/claude_ciego_clase3_20261106/work/K18/'
acyl = {
 'pent4ynoyl':'[CH]#C[CH2][CH2]C(=O)[NX3]',
 'pent3ynoyl':'[CH3]C#C[CH2]C(=O)[NX3]',
 'pent2ynoyl':'[CH3][CH2]C#CC(=O)[NX3]',
 'but2ynoyl':'[CH3]C#CC(=O)[NX3]',
 'propioloyl':'[CH]#CC(=O)[NX3]',
 'but3ynoyl':'[CH]#C[CH2]C(=O)[NX3]',
 'Mebut3ynoyl':'[CH]#C[CH]([CH3])C(=O)[NX3]',
 'pentadienoyl24':'[CH2]=[CH][CH]=[CH]C(=O)[NX3]',
 'sorboyl':'[CH3][CH]=[CH][CH]=[CH]C(=O)[NX3]',
 'cbut1enCO':'O=C([NX3])C1=CCC1',
 'cbut2enCO':'O=C([NX3])[CH]1C=CC1',
 'MeCyPrCO':'[CH2]=C1C[CH]1C(=O)[NX3]',
 'cypropylideneacetyl':'O=C([NX3])[CH]=C1CC1',
 'bicbutCO':'O=C([NX3])C12CC1C2',
 'furfurylN':'[NX3;!$(N-C=O)][CH2]c1ccco1',
 'furoyl':'O=C([NX3])c1ccco1',
 'cyclopropylCO':'O=C([NX3])[CH]1[CH2][CH2]1',
 'acryloyl':'[CH2]=[CH]C(=O)[NX3]',
}
amine = {
 'Ile_OEt':'[CH3][CH2]OC(=O)[CH]([NX3]C=O)[CH]([CH3])[CH2][CH3]',
 'Leu_OEt':'[CH3][CH2]OC(=O)[CH]([NX3]C=O)[CH2][CH]([CH3])[CH3]',
 'tLeu_OEt':'[CH3][CH2]OC(=O)[CH]([NX3]C=O)C([CH3])([CH3])[CH3]',
 'aMeVal_OEt':'[CH3][CH2]OC(=O)C([CH3])([NX3]C=O)[CH]([CH3])[CH3]',
 'Nle_OEt':'[CH3][CH2]OC(=O)[CH]([NX3]C=O)[CH2][CH2][CH2][CH3]',
 'Val_OEt':'[CH3][CH2]OC(=O)[CH]([NX3]C=O)[CH]([CH3])[CH3]',
 'Ala_OEt':'[CH3][CH2]OC(=O)[CH]([CH3])[NX3]C=O',
 'Aib_OEt':'[CH3][CH2]OC(=O)C([CH3])([CH3])[NX3]C=O',
 'Deg_OEt':'[CH3][CH2]OC(=O)C([CH2][CH3])([CH2][CH3])[NX3]C=O',
 'Ile_OMe':'[CH3]OC(=O)[CH]([NX3]C=O)[CH]([CH3])[CH2][CH3]',
 'Leu_OMe':'[CH3]OC(=O)[CH]([NX3]C=O)[CH2][CH]([CH3])[CH3]',
 'tLeu_OMe':'[CH3]OC(=O)[CH]([NX3]C=O)C([CH3])([CH3])[CH3]',
 'aMeVal_OMe':'[CH3]OC(=O)C([CH3])([NX3]C=O)[CH]([CH3])[CH3]',
 'anyAA_OEt_amide':'[CH3][CH2]OC(=O)[CX4][NX3]C=O',
 'Ile_acid':'OC(=O)[CH]([NX3]C=O)[CH]([CH3])[CH2][CH3]',
 'Leu_acid':'[OH]C(=O)[CH]([NX3]C=O)[CH2][CH]([CH3])[CH3]',
 'tLeu_acid':'[OH]C(=O)[CH]([NX3]C=O)C([CH3])([CH3])[CH3]',
}
def run(path, smicol, label, extra=None):
    pa={k:Chem.MolFromSmarts(v) for k,v in acyl.items()}
    pm={k:Chem.MolFromSmarts(v) for k,v in amine.items()}
    ca={k:[] for k in acyl}; cm={k:[] for k in amine}
    n=0
    with open(path,newline='',encoding='utf-8') as fh:
        r=csv.DictReader(fh)
        for row in r:
            s=row[smicol]
            if extra and not extra(row): continue
            m=Chem.MolFromSmiles(s)
            if m is None: continue
            n+=1
            for k,p in pa.items():
                if m.HasSubstructMatch(p): ca[k].append(s)
            for k,p in pm.items():
                if m.HasSubstructMatch(p): cm[k].append(s)
    print(f'== {label}: {n} structures')
    for k in acyl: print(f'  acyl {k:22s} {len(ca[k]):6d}  e.g. {ca[k][:2]}')
    for k in amine: print(f'  amine {k:21s} {len(cm[k]):6d}  e.g. {cm[k][:3]}')
    return ca,cm
if __name__=='__main__':
    run(W+'train_window.csv','smiles','train window')
