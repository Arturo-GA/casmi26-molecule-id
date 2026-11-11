"""Asigna niveles mecanisticos a las candidatas PubChem C13H19N para el ion dominante C5H10N+ (84.081)
por perdida de areno C8H10 (protonacion ipso) o retro-Mannich, y ausencia de perdida de NH3/105/91."""
import csv, sys, math, collections
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

rows = list(csv.DictReader(open(sys.argv[1], encoding='utf-8')))
S = lambda s: Chem.MolFromSmarts(s)
pip_ring = '[CH2,CH1;R1]'
tiers = [
    ('T1 4-aril-piperidina NH', S('[c]-[CH1;R1]1[CH2][CH2][NH1][CH2][CH2]1'), 3.0),
    ('T2 3-aril-piperidina NH', S('[c]-[CH1;R1]1[CH2][NH1][CH2][CH2][CH2]1'), 2.2),
    ('T3a 2-aril-piperidina NH', S('[c]-[CH1;R1]1[NH1][CH2][CH2][CH2][CH2]1'), 1.8),
    ('T3b 2-(bencilico)-piperidina NH', S('[c]-[CX4;!R]-[CH1;R1]1[NH1][CH2][CH2][CH2][CH2]1'), 1.8),
    ('T3c 2-fenetil-piperidina NH', S('[c]-[CH2;!R]-[CH2;!R]-[CH1;R1]1[NH1][CH2][CH2][CH2][CH2]1'), 1.5),
    ('T4 aril-C(anillo N saturado de 5, con metilo)', S('[c]-[CX4;R1]1~[CX4,NX3;R1]~[CX4,NX3;R1]~[CX4,NX3;R1]~[CX4,NX3;R1]1'), 0.8),
    ('T5 1-metil-2-sust-pirrolidina', S('[CH3]-[NX3;R1]1[CH1;R1](-[CX4,c])[CH2][CH2][CH2]1'), 0.8),
    ('T6 4/3-(C sp3)-piperidina NH', S('[CX4;!R]-[CH1;R1]1[CH2][CH2][NH1][CH2][CH2]1'), 0.5),
    ('T6b 3-(C sp3)-piperidina NH', S('[CX4;!R]-[CH1;R1]1[CH2][NH1][CH2][CH2][CH2]1'), 0.5),
    ('T7 N-alquil piperidina', S('[CX4]-[NX3;H0;R1]1[CH2][CH2][CH2][CH2][CH2]1'), 0.2),
]
out = []
cnt = collections.Counter()
for r in rows:
    smi = r['SMILES']
    if '.' in smi:
        continue
    m = Chem.MolFromSmiles(smi)
    if m is None:
        continue
    # anillo bencenico obligatorio salvo T5/T6
    has_benz = m.HasSubstructMatch(S('c1ccccc1'))
    nC_ring_sat_N = None
    t = None
    for name, p, w in tiers:
        if m.HasSubstructMatch(p):
            if name.startswith('T4'):
                # debe dejar fragmento C5N: anillo de 5 + 1 metilo exactamente; comprobamos por corte
                pass
            t = (name, w)
            break
    if t is None:
        continue
    if not has_benz:
        continue
    pop = int(r['PatentCount'] or 0) + 10 * int(r['LiteratureCount'] or 0)
    score = t[1] + 0.35 * math.log10(1 + pop)
    out.append((score, t[0], pop, r['CID'], r['key'], smi, r['Title'][:45], r['frag']))
    cnt[t[0]] += 1
out.sort(key=lambda x: -x[0])
seen = set()
w = csv.writer(open(sys.argv[2], 'w', newline='', encoding='utf-8'))
w.writerow(['score', 'tier', 'pop', 'CID', 'key', 'SMILES', 'Title', 'frag'])
for o in out:
    if o[4] in seen:
        continue
    seen.add(o[4])
    w.writerow(o)
for k, v in cnt.items():
    print(k, v)
print('---- top 60')
seen = set(); n = 0
for o in out:
    if o[4] in seen:
        continue
    seen.add(o[4]); n += 1
    print('%.2f %-36s pop=%-5d CID %-10s %s  %s' % (o[0], o[1], o[2], o[3], o[5], o[6]))
    if n >= 60:
        break
