import sys,csv,json,pickle
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
B='/home/user/casmi26-molecule-id/experiments/sesion_20261208/exp03/'
labels={l['molecule_id']:l for l in json.load(open(B+'panel/labels.json'))}
rows=list(csv.DictReader(open(B+'base531/results/replay_ranked.csv')))
enum=rdMolStandardize.TautomerEnumerator()
def k14(s):
    m=Chem.MolFromSmiles(str(s))
    if m is None: return None
    try:
        m=enum.Canonicalize(m)
        m=Chem.MolFromSmiles(Chem.MolToSmiles(m,isomericSmiles=False))
        return MolToInchiKey(m)[:14]
    except Exception: return None
def is_canon(s):
    m=Chem.MolFromSmiles(str(s))
    return bool(m) and Chem.MolToSmiles(m)==s
tot_noncanon=0; tot=0; truth_noncanon=0; truth_found=0
for r in rows:
    cands=[c for c in r['smiles'].split(';') if c]
    lab=labels.get(r['molecule_id'])
    truth=(lab or {}).get('truth_metric_key') or (lab or {}).get('key')
    for c in cands:
        tot+=1
        nc = not is_canon(c)
        tot_noncanon += nc
        if truth and k14(c)==truth:
            truth_found+=1; truth_noncanon += nc
print("candidatas no canonicas: %d/%d (%.1f%%)"%(tot_noncanon,tot,100*tot_noncanon/tot))
print("verdades localizadas en las listas:",truth_found)
print("de ellas, no canonicas: %d (%.1f%%)"%(truth_noncanon,100*truth_noncanon/max(truth_found,1)))
