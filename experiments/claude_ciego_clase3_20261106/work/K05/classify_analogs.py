import re, sys, collections
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

lines = open(sys.argv[1], encoding='utf-8').read().splitlines()[1:]
pat = re.compile(r'cos~([0-9.]+).*?dM\s+([+-][0-9.]+).*?\s(\S+)\s+(\S+)\s+(\[[^\]]+\][+-]?)\s+(\S+)\s*$')
recs = []
for ln in lines:
    m = pat.search(ln)
    if not m:
        continue
    cos, dm, formula, src, add, smi = m.groups()
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        continue
    recs.append((float(cos), float(dm), formula, src, add, smi, mol))

classes = {
    'A 4-aril-piperidina NH (C-C)': '[c]-[CH1;R1]1[CH2][CH2][NH1][CH2][CH2]1',
    'B 4-bencil/alquil-piperidina NH (C sp3)': '[CX4;!R]-[CH1;R1]1[CH2][CH2][NH1][CH2][CH2]1',
    'C 2-aril-piperidina NH': '[c]-[CH1;R1]1[NH1][CH2][CH2][CH2][CH2]1',
    'D 2-(C sp3)-piperidina NH': '[CX4;!R]-[CH1;R1]1[NH1][CH2][CH2][CH2][CH2]1',
    'E 3-aril-piperidina NH': '[c]-[CH1;R1]1[CH2][NH1][CH2][CH2][CH2]1',
    'F 3-(C sp3)-piperidina NH': '[CX4;!R]-[CH1;R1]1[CH2][NH1][CH2][CH2][CH2]1',
    'G 4-O-piperidina NH': '[O]-[CH1;R1]1[CH2][CH2][NH1][CH2][CH2]1',
    'H 4-N-piperidina NH': '[N]-[CH1;R1]1[CH2][CH2][NH1][CH2][CH2]1',
    'I N-alquil piperidina (terciaria)': '[CX4]-[NX3;R1;H0]1[CH2][CH2][CH2][CH2][CH2]1',
    'J 1-metil-2-sust-pirrolidina': '[CH3]-[NX3;R1]1[CH1;R1][CH2][CH2][CH2]1',
    'K 2-sust-pirrolidina NH': '[!#1]-[CH1;R1]1[NH1][CH2][CH2][CH2]1',
    'L 3-(C)-piperidina NH (cualquier)': '[#6]-[CH1;R1]1[CH2][NH1][CH2][CH2][CH2]1',
}
cpat = {k: Chem.MolFromSmarts(v) for k, v in classes.items()}
by = collections.defaultdict(list)
for r in recs:
    for k, p in cpat.items():
        if r[6].HasSubstructMatch(p):
            by[k].append(r)
for k in classes:
    lst = sorted(by[k], key=lambda r: -r[0])
    cs = [r[0] for r in lst]
    print('=== %s : n=%d  max=%.3f  median=%.3f' % (k, len(lst), max(cs) if cs else 0, sorted(cs)[len(cs)//2] if cs else 0))
    for r in lst[:12]:
        print('   %.3f %+9.4f %-12s %-12s %s' % (r[0], r[1], r[2], r[3], r[5]))
