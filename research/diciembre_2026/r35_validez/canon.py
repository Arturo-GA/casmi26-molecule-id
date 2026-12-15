"""Comprueba el atajo de canonicalizacion (pitfall 5.1 de arXiv 2606.19624):
si la verdad entra en la lista con una cadena distinta a la de los senuelos,
un modelo que mire la cadena puede acertar sin usar el espectro."""
import sys,csv,json,pickle
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
B='/home/user/casmi26-molecule-id/experiments/sesion_20261208/exp03/'
labels={l['molecule_id']:l for l in json.load(open(B+'panel/labels.json'))}
rows=list(csv.DictReader(open(B+'base531/results/replay_ranked.csv')))
def canon(s):
    m=Chem.MolFromSmiles(str(s))
    return Chem.MolToSmiles(m) if m else None
n_can=0; n_tot=0; n_truth_literal=0; n_truth_present=0
for r in rows:
    cands=[c for c in r['smiles'].split(';') if c]
    n_tot+=len(cands)
    n_can+=sum(1 for c in cands if canon(c)==c)
    lab=labels.get(r['molecule_id'])
    if not lab: continue
    tsmi=lab.get('smiles')
    if tsmi in cands: n_truth_literal+=1
    tc=canon(tsmi)
    if tc and tc in [canon(c) for c in cands]: n_truth_present+=1
print("candidatas totales:",n_tot)
print("candidatas ya en forma canonica de RDKit: %d (%.1f%%)"%(n_can,100*n_can/n_tot))
print("consultas donde la cadena LITERAL de labels.json aparece en la lista:",n_truth_literal,"de",len(rows))
print("consultas donde la verdad aparece tras canonicalizar:",n_truth_present,"de",len(rows))
