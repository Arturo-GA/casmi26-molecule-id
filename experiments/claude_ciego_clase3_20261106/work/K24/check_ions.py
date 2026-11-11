# Verifica iones del modelo N-aciluria (EDC) de un acido biliar dihidroxilado monosulfatado: [M+H]+ C32H58N3O7S+
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit import Chem
E = 0.000548579909
mono = {'C':12.0,'H':1.00782503207,'N':14.0030740048,'O':15.99491461956,'S':31.97207100}
import re
def mass(f):
    m=0.0
    for el,n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        m += mono[el]*(int(n) if n else 1)
    return m - E
obs = {
 'C32H58N3O7S':[628.40100,628.39899],
 'C32H58N3O4':[548.4422,548.4424], 'C32H56N3O3':[530.4310,530.4313],
 'C29H53N2O3':[477.4047,477.4039], 'C29H51N2O2':[459.3939,459.3947], 'C29H49N2O':[441.3829],
 'C27H46NO3':[432.3472,432.3470], 'C27H44NO2':[414.3352,414.3361],
 'C24H35O':[339.2664], 'C8H20N3O':[174.1607,174.1603], 'C6H13N2O':[129.1024,129.1023],
 'C5H15N2':[103.1233], 'C5H12N':[86.0971,86.0971], 'C5H10N':[84.0814], 'C3H8N':[58.0660],
}
for f,vals in obs.items():
    t = mass(f)
    print(f"{f:14s} teor {t:.4f}  " + "  ".join(f"{v:.4f} ({(v-t)/t*1e6:+.1f} ppm)" for v in vals))
# perdidas neutras
for name,f in [('SO3','O3S'),('EtNCO','C3H5NO'),('Me2NH','C2H7N'),('H2O','H2O')]:
    print(name, round(mass(f)+E,4))
smi='CC(CCC(=O)N(CCCN(C)C)C(=O)NCC)C1CCC2C3C(O)CC4CC(OS(=O)(=O)O)CCC4(C)C3CCC12C'
m=Chem.MolFromSmiles(smi); print('M neutra N-aciluria', round(ExactMolWt(m),4), '[M+H]+', round(ExactMolWt(m)+1.007276,4), '[M+NH4]+ supuesto', round(ExactMolWt(m)+18.033823,4))
