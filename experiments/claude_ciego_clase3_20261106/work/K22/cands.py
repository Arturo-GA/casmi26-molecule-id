import csv, sys
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
te = rdMolStandardize.TautomerEnumerator()
def key(smi):
    m = Chem.MolFromSmiles(smi)
    m = te.Canonicalize(m)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(m)[:14], CalcMolFormula(m)
pub = {}
for r in csv.DictReader(open('pubchem_C12H15NO3.csv', encoding='utf-8')):
    pub[r['key']] = (r['CID'], r['pop'], r['Title'][:40])
cands = [l.split('#')[0].strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]
seen = set()
for s in cands:
    k, f = key(s)
    dup = 'DUP' if k in seen else ''
    seen.add(k)
    p = pub.get(k)
    print('%-14s %-10s %-4s %-45s %s' % (k, f, dup, s, ('PubChem CID %s pop %s %s' % p) if p else 'NO_PUBCHEM'))
