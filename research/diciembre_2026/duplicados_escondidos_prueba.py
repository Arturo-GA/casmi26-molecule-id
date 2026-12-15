"""Pares que los catalogos guardan como entradas DISTINTAS (InChIKey14 plano distinto)
pero que la METRICA colapsa a la misma clave. Cada par asi es un puesto muerto escondido
si el pipeline deduplica por la clave plana."""
import sys
sys.path.insert(0,'/tmp/rd0303')
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
te = rdMolStandardize.TautomerEnumerator()
def plano(s):
    m=Chem.MolFromSmiles(s)
    if m is None: return None
    m=Chem.Mol(m); Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(m)[:14]
def metrica(s):
    m=Chem.MolFromSmiles(s)
    if m is None: return None
    m=Chem.Mol(m); Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(te.Canonicalize(m))[:14]
PARES = {
 '2-piridona / 2-hidroxipiridina': ('O=c1cccc[nH]1','Oc1ccccn1'),
 'amida / acido imidico': ('CC(=O)Nc1ccccc1','CC(O)=Nc1ccccc1'),
 'enol / ceto de dicetona': ('CC(O)=CC(C)=O','CC(=O)CC(C)=O'),
 'uracilo / forma enol': ('O=c1cc[nH]c(=O)[nH]1','Oc1cc[nH]c(O)n1'),
 'citosina / tautomero imino': ('Nc1cc[nH]c(=O)n1','N=c1cc[nH]c(O)[nH]1'),
 'guanina / tautomero enol': ('Nc1nc2[nH]cnc2c(=O)[nH]1','Nc1nc2[nH]cnc2c(O)n1'),
 'flavonol 3-ol / 3-ona': ('Oc1cc(O)c2c(=O)c(O)c(-c3ccccc3)oc2c1','O=C1C(=O)c2c(O)cc(O)cc2OC1c1ccccc1'),
 'acido ascorbico / tautomero': ('OCC(O)C1OC(=O)C(O)=C1O','OCC(O)C1OC(O)=C(O)C1=O'),
 'warfarina abierta / enol': ('CC(=O)CC(c1ccccc1)c1c(O)oc2ccccc2c1=O','CC(O)=CC(c1ccccc1)c1c(O)oc2ccccc2c1=O'),
 'nitroso / oxima': ('CC(C)N=O','CC(C)=NO'),
 'tiourea / isotiourea': ('NC(N)=S','NC(=N)S'),
 'imidazol N1 / N3 sustituido distinto': ('Cc1cnc[nH]1','Cc1c[nH]cn1'),
}
print('rdkit', Chem.rdBase.rdkitVersion)
print(f'{"par":36s} {"plano igual":>12s} {"metrica igual":>14s} {"duplicado escondido":>21s}')
n=0
for nom,(a,b) in PARES.items():
    pa,pb = plano(a),plano(b); ma,mb = metrica(a),metrica(b)
    if None in (pa,pb,ma,mb): print(f'{nom:36s} {"NO PARSEA":>12s}'); continue
    pe, me = pa==pb, ma==mb
    esc = (not pe) and me
    n += esc
    print(f'{nom:36s} {str(pe):>12s} {str(me):>14s} {("SI" if esc else "-"):>21s}')
print(f'\npares con clave plana distinta pero clave de metrica igual: {n} de {len(PARES)}')
print('cada uno de esos, si los dos estan en una lista, es un puesto que no puede acertar dos veces')
