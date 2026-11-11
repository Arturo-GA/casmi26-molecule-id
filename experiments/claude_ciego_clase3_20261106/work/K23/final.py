from rdkit import Chem
gen = dict(l.rstrip('\n').split('\t') for l in open('gen_all.tsv'))
order = [
 ('pubchem','25052183','C1=CC(=C(C=C1N2C=C(C3=CC(=C(C=C32)F)F)C#N)O)C(=O)O'),
 ('generada','','indole_cn3_F46_a_2OH4yl_benzoic'),
 ('generada','','indole_cn3_F45_a_2OH4yl_benzoic'),
 ('generada','','indole_cn3_F57_a_2OH4yl_benzoic'),
 ('pubchem','58056638','C1=CC(=C(C=C1C2=CC(=C3N2C=C(C=C3F)F)C#N)O)C(=O)O'),
 ('generada','','indole_cn3_F67_a_2OH4yl_benzoic'),
 ('generada','','indole_cn3_F47_a_2OH4yl_benzoic'),
 ('generada','','indole_cn3_F56_b_2OH5yl_benzoic'),
 ('generada','','indole_cn3_F56_g_3OH4yl_benzoic'),
 ('generada','','indole_cn3_F56_i_4OH3yl_benzoic'),
 ('generada','','indole_cn3_F56_c_2OH3yl_benzoic'),
 ('generada','','indole_cn3_F56_f_2OH6yl_benzoic'),
 ('generada','','indole_cn3_F56_h_3OH5yl_benzoic'),
 ('generada','','indole_cn2_F56_a_2OH4yl_benzoic'),
 ('generada','','indolizine_F67_a_2OH4yl_benzoic'),
 ('generada','','indolizine_F57_a_2OH4yl_benzoic'),
 ('generada','','indolizine_F78_a_2OH4yl_benzoic'),
 ('generada','','indole_cn3_F46_b_2OH5yl_benzoic'),
 ('generada','','indole_cn3_F57_b_2OH5yl_benzoic'),
 ('generada','','indolizine_F56_a_2OH4yl_benzoic'),
 ('generada','','indolizine_F58_a_2OH4yl_benzoic'),
 ('pubchem','110448411','C1=CC(=CC(=C1)N2C(C3=C(C2=O)C(=CC(=C3)F)F)C#N)C(=O)O'),
 ('generada','','indole_cn3_F45_b_2OH5yl_benzoic'),
 ('pubchem','139615798','CC1=C(C=CC=C1OC2=CC(=C(C(=C2F)C#N)C#N)F)C(=O)O'),
 ('generada','','indole_cn3_F67_b_2OH5yl_benzoic'),
]
seen=set()
with open('final_smiles.txt','w') as fh, open('final_table.tsv','w') as ft:
    for i,(src,cid,x) in enumerate(order,1):
        smi = gen[x] if src=='generada' else x
        m=Chem.MolFromSmiles(smi); can=Chem.MolToSmiles(m)
        ik=Chem.MolToInchiKey(m)[:14]
        assert ik not in seen, (i,x); seen.add(ik)
        fh.write(can+'\n'); ft.write(f'{i}\t{src}\t{cid}\t{x}\t{can}\t{ik}\n')
        print(i,src,cid,x,can,ik)
print(len(seen))
