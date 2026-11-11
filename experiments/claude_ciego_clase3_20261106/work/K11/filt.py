import csv, sys
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
fn = sys.argv[1]
pat_tryp = Chem.MolFromSmarts('c1ccc2c(c1)c(CC[NX3])c[nX3]2')
pat_tryp_nh = Chem.MolFromSmarts('c1ccc2c(c1)c(CC[NX3])c[nH]2')
pat_acyltryp = Chem.MolFromSmarts('c1ccc2c(c1)c(CC[NX3;H1]C(=O))c[nH]2')
pat_ind = Chem.MolFromSmarts('c1ccc2c(c1)ccn2')
rows = list(csv.DictReader(open(fn, encoding='utf-8')))
out = []
for r in rows:
    m = Chem.MolFromSmiles(r['SMILES'])
    if m is None: continue
    nt = len(m.GetSubstructMatches(pat_tryp))
    ntn = len(m.GetSubstructMatches(pat_tryp_nh))
    na = len(m.GetSubstructMatches(pat_acyltryp))
    ni = len(m.GetSubstructMatches(pat_ind))
    if ni >= 1 and nt >= 1:
        out.append((na, ntn, nt, ni, r['CID'], r['PatentCount'], r['LiteratureCount'], float(r['frag']), r['SMILES'], r['Title'][:60]))
out.sort(key=lambda x: (-x[0], -x[1], -x[2], -x[3]))
print(len(out), 'with indole + tryptamine-ethyl')
for o in out[:80]:
    print(o[0], o[1], o[2], o[3], o[4], 'pat', o[5], 'lit', o[6], 'frag %.3f' % o[7], o[8], '|', o[9])
