import sys
sys.path.insert(0, r'C:/Users/Arturo/AppData/Local/Temp/claude/eb800354dc7f5661/bdeb9e28-9b75-4666-9d53-2a188cb062a0/scratchpad/w1/headroom')
import prep_classify as PC
from rdkit import Chem
tests = {
 'isoquercitrin': 'OC[C@H]1O[C@@H](Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)[C@H](O)[C@@H](O)[C@@H]1O',
 'rutin': 'C[C@@H]1O[C@@H](OC[C@H]2O[C@@H](Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)[C@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@H](O)[C@H]1O',
 'oleanolic': 'CC1(C)CC[C@]2(C(=O)O)CC[C@]3(C)C(=CC[C@@H]4[C@@]5(C)CC[C@H](O)C(C)(C)[C@@H]5CC[C@]43C)[C@@H]2C1',
 'cholesterol': 'CC(C)CCC[C@@H](C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)CC[C@]4(C)[C@H]3CC[C@]12C',
 'berberine': 'COc1ccc2cc3[n+](cc2c1OC)CCc1cc2c(cc1-3)OCO2',
 'gly-ala-phe': 'NCC(=O)NC(C)C(=O)NC(Cc1ccccc1)C(=O)O',
 'oleic': 'CCCCCCCC/C=C\CCCCCCCC(=O)O',
 'caffeine': 'Cn1cnc2c1c(=O)n(C)c(=O)n2C',
 'scopoletin': 'COc1cc2ccc(=O)oc2cc1O',
 'artemisinin': 'C[C@@H]1CC[C@H]2[C@@H](C)C(=O)O[C@@H]3O[C@@]4(C)CC[C@@H]1[C@]32OO4',
 'chlorogenic': 'O=C(/C=C/c1ccc(O)c(O)c1)O[C@@H]1C[C@](O)(C(=O)O)C[C@@H](O)[C@H]1O',
 'menthol': 'CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O',
 'salicin': 'OC[C@H]1O[C@@H](Oc2ccccc2CO)[C@H](O)[C@@H](O)[C@@H]1O',
}
for k, s in tests.items():
    m = Chem.MolFromSmiles(s)
    c, f = PC.classify(m)
    print(f'{k:14s} {c:28s} glyco={f.get("glycoside")} sugar={f.get("sugar")} nps={PC.npscore(m):.2f}')
