import csv, sys
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
rows = list(csv.DictReader(open(sys.argv[1], encoding='utf-8')))
pats = {
 # Type C: Phe skeleton (benzyl-CH(N)-C(=O)O) with N acylated/formylated, any ester/acid
 'C_Phe_Nacyl': '[cH1]1[cH1][cH1][cH1][cH1]c1[CH2][CH1]([NX3][CX3]=O)C(=O)[OX2]',
 'C_Phe_any': '[cH1]1[cH1][cH1][cH1][cH1]c1[CH2][CH1](N)C(=O)O',
 # Type A: acyloxy-phenyl-CH2CH2-N-acyl or aryl-CH(CH3)-N-acyl with aryl ester
 'A_tyr': 'CC(=O)Oc1ccc(cc1)[CH2][CH2]N',
 'A_aryl_OAc_ethylN': 'CC(=O)Oc1ccccc1.[CH2][CH2]NC(C)=O',
 'A_OAc_any': 'CC(=O)Oc',
 # Type B: unsubstituted anilide + methyl ester
 'B_anilide_OMe': '[cH1]1[cH1][cH1][cH1][cH1]c1[NH1]C(=O)[#6].[CH3]OC(=O)[#6]',
}
cp = {k: Chem.MolFromSmarts(v) for k, v in pats.items()}
out = {k: [] for k in pats}
for r in rows:
    m = Chem.MolFromSmiles(r['ConnectivitySMILES'] or r['SMILES'])
    if m is None: continue
    for k, p in cp.items():
        if m.HasSubstructMatch(p):
            out[k].append((int(r['pop'] or 0), r['CID'], r['key'], r['ConnectivitySMILES'], r['Title'][:50], r['frag'][:5]))
for k, lst in out.items():
    lst.sort(reverse=True)
    print('==', k, len(lst))
    for x in lst[:40]:
        print('  pop %5d CID %-10s %s frag %s %s | %s' % (x[0], x[1], x[2], x[5], x[3], x[4]))
