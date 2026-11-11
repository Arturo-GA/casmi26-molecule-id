# Genera candidatas: N-acilureas de EDC con acidos biliares dihidroxilados monosulfatados,
# y alternativas de igual formula (C32H57N3O7S).
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import ExactMolWt

# Nucleo 5beta-colano con marcadores: {R} = grupo en C24 (acilo), {O3},{O6},{O7},{O12} sustituyentes en C3, C6, C7, C12
# Plantilla basada en acido colico (3a,7a,12a), con posiciones editables.
# C[C@H](CC C(=O)X)[C@H]1CC[C@@H]2[C@@]1([C@H](C[C@H]3[C@H]2[C@@H](C[C@H]4[C@@]3(CC[C@H](C4)O3)C)O7)O12)C
def core(o3=None, o6=None, o7=None, o12=None, acyl='C(=O)O'):
    s12 = f"[C@H]({o12})" if o12 else "C"
    s7 = f"[C@@H]({o7})" if o7 else "C"
    # C6 sits between C5 (C4 ring atom) and C7
    if o6:
        ringB = f"[C@H]3[C@H]2{s7}[C@@H]({o6})[C@H]4"
        ringB = f"[C@H]3[C@H]2{s7}[C@H]({o6})[C@H]4"
    else:
        ringB = f"[C@H]3[C@H]2{s7}C[C@H]4"
    s3 = f"[C@H](C4){o3}" if o3 else "C(C4)"
    if o3:
        smi = f"C[C@H](CC{acyl})[C@H]1CC[C@@H]2[C@@]1({s12}C{ringB}[C@@]3(CC{s3.replace('(C4)','(C4)')})C)C"
    # build explicitly to avoid template errors
    a3 = f"[C@H]({o3})" if o3 else "C"
    smi = (f"C[C@H](CC{acyl})[C@H]1CC[C@@H]2[C@@]1(C)" +
           f"{s12 if o12 else 'C'}C[C@H]3[C@H]2" +
           (f"[C@@H]({o7})" if o7 else "C") +
           (f"[C@H]({o6})" if o6 else "C") +
           f"[C@H]4C{a3}CC[C@]34C")
    return smi

SULF = "OS(=O)(=O)O"
U_DMAP = "C(=O)N(CCCN(C)C)C(=O)NCC"     # acilo en N-dimetilaminopropilo; N'-etilo
U_ET = "C(=O)N(CC)C(=O)NCCCN(C)C"       # acilo en N-etilo; N'-dimetilaminopropilo
O_ISO = "C(=O)OC(=NCC)NCCCN(C)C"        # O-acilisourea
AMIDE_A = "C(=O)N(CCC(N)=O)CCCN(C)C"    # amida terciaria N-carbamoiletil
QUAT = "C(=O)NCCC[N+](C)(C)CCC(N)=O"    # amonio cuaternario + sulfato (zwitterion)
BALA = "C(=O)NCCC(=O)NCCCN(C)C"         # beta-alanil-DMAPA
LYS = "C(=O)NC(CCCCN)C(=O)N(C)C"        # lisina dimetilamida (alfa)
LYSE = "C(=O)NCCCCC(N)C(=O)N(C)C"       # lisina dimetilamida (epsilon)

cands = []
pat = {
 'CDCA-3S': dict(o3=SULF, o7='O'),
 'DCA-3S': dict(o3=SULF, o12='O'),
 'HDCA-3S': dict(o3=SULF, o6='O'),
 'CDCA-7S': dict(o3='O', o7=SULF),
 'DCA-12S': dict(o3='O', o12=SULF),
 'HDCA-6S': dict(o3='O', o6=SULF),
 '7,12-diOH-7S': dict(o7=SULF, o12='O'),
 '7,12-diOH-12S': dict(o7='O', o12=SULF),
}
heads = {'urea_DMAPacyl': U_DMAP, 'urea_Etacyl': U_ET, 'O-acylisourea': O_ISO, 'amideA': AMIDE_A,
         'quat': QUAT, 'bAla-DMAPA': BALA, 'LysNMe2_a': LYS, 'LysNMe2_e': LYSE}
out = []
for bn, kw in pat.items():
    for hn, h in heads.items():
        smi = core(acyl=h, **kw)
        m = Chem.MolFromSmiles(smi)
        if m is None:
            print('BAD', bn, hn, smi); continue
        f = CalcMolFormula(m)
        out.append((bn, hn, Chem.MolToSmiles(m), f, ExactMolWt(m)))
for o in out:
    print(o[0], o[1], o[3], round(o[4], 4), o[2])
with open('cands_all.tsv', 'w') as fh:
    for o in out:
        fh.write('\t'.join([o[0], o[1], o[2], o[3]]) + '\n')
