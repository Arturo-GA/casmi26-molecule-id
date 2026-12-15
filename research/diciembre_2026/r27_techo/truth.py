import sys,csv,json,statistics as st
sys.path.insert(0,'/tmp/r26'); import frag_ext as F
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
B='/home/user/casmi26-molecule-id/experiments/sesion_20261208/exp03/'
labels={l['molecule_id']:l for l in json.load(open(B+'panel/labels.json'))}
enum=rdMolStandardize.TautomerEnumerator()
def k14(s):
    m=Chem.MolFromSmiles(str(s))
    if m is None: return None
    try:
        m=enum.Canonicalize(m)
        m=Chem.MolFromSmiles(Chem.MolToSmiles(m,isomericSmiles=False))
        return MolToInchiKey(m)[:14]
    except Exception: return None
rows=list(csv.DictReader(open(B+'base531/results/replay_ranked.csv')))
print("consultas:",len(rows),"etiquetas:",len(labels))
hits=0; miss=[]
for r in rows:
    mid=r['molecule_id']; lab=labels.get(mid)
    if not lab: continue
    truth=lab.get('truth_metric_key') or lab.get('key')
    cands=[c for c in r['smiles'].split(';') if c]
    keys=[k14(c) for c in cands]
    pos=keys.index(truth)+1 if truth in keys else 0
    if pos==1: hits+=1
    else: miss.append((mid,pos,cands,keys,truth,lab.get('smiles')))
print("top-1 correcto:",hits,"| fallos:",len(miss))
json.dump([(m,p) for m,p,*_ in miss],open('/tmp/r27/miss.json','w'))
import pickle; pickle.dump(miss,open('/tmp/r27/miss.pkl','wb'))
