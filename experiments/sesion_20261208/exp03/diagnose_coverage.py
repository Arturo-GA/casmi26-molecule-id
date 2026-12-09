"""Post-evaluation diagnostic: can a true conjugate be generated from a measured parent?"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from chemistry import blocks, products, read_parent
from evaluate_rescues import REPO, key


CARBOXY = Chem.MolFromSmarts("[CX3](=[OX1])-[O,N;!R,$([O,N;R])]")
GLYCOSIDE = Chem.MolFromSmarts("[C;X4;r5,r6]([O;R])-[O;X2;!R]-[#6]")


def cleave(mol, left, right):
    work = Chem.RWMol(mol)
    work.RemoveBond(left,right)
    work.AddBond(left,work.AddAtom(Chem.Atom(8)),Chem.BondType.SINGLE)
    try:
        product = work.GetMol()
        Chem.SanitizeMol(product)
        parts = Chem.GetMolFrags(product,asMols=True)
    except ValueError:
        return []
    return parts if len(parts)==2 else []


def inverse(smiles, inventory):
    mol = Chem.MolFromSmiles(smiles)
    answers = set()
    if mol is None or len(Chem.GetMolFrags(mol))!=1:
        return answers
    targets = [(x[0],x[2],"glycoside") for x in mol.GetSubstructMatches(GLYCOSIDE)]
    for acyl,_,nuc in mol.GetSubstructMatches(CARBOXY):
        atom = mol.GetAtomWithIdx(nuc)
        targets.append((acyl,nuc,"amide" if atom.GetSymbol()=="N" else "ester"))
    for left,right,family in targets:
        parts = cleave(mol,left,right)
        if not parts:
            continue
        for a,b in (parts,parts[::-1]):
            bkey = Chem.MolToInchiKey(b)[:14]
            if (family,bkey) not in inventory:
                continue
            parent = Chem.MolToSmiles(a)
            a = read_parent(parent)
            if a is None:
                continue
            block = inventory[family,bkey]
            if any(key(generated)==key(smiles) for generated,_,_ in products(a,block)):
                answers.add((family,bkey,key(parent),Chem.MolToInchiKey(a)[:14],rdMolDescriptors.CalcMolFormula(a)))
    return answers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    RDLogger.DisableLog("rdApp.*")
    labels = (pd.DataFrame(json.loads(args.labels.read_text(encoding="utf-8")))
              if args.labels.suffix==".json" else pd.read_csv(args.labels))
    inventory = {(b.family,b.key):b for b in blocks() if not b.name.endswith("-control")}
    records = []
    for row in labels.to_dict(orient="records"):
        s = row.get("truth_smiles",row.get("smiles"))
        for family,bkey,akey,raw,formula in inverse(s,inventory):
            records.append(dict(molecule_id=row["molecule_id"],family=family,block_key=bkey,parent_metric=akey,
                                parent_raw=raw,parent_formula=formula))
    frame = pd.DataFrame(records,columns=["molecule_id","family","block_key","parent_metric","parent_raw","parent_formula"])
    args.out.mkdir(exist_ok=True,parents=True)
    wanted = set(frame.parent_metric)
    train_parent = defaultdict(set)
    if wanted:
        train = pq.read_table(REPO/"data/train.parquet",columns=["normalized_smiles","adduct"],
            filters=[("molecular_formula","in",sorted(set(frame.parent_formula)))]).to_pandas().drop_duplicates()
        for smiles,g in train.groupby("normalized_smiles"):
            metric = key(smiles)
            if metric in wanted:
                train_parent[metric].update(g.adduct.dropna())
    frame["parent_adducts"] = pd.Series([";".join(sorted(train_parent[k])) for k in frame.parent_metric],dtype="string")
    frame.to_csv(args.out/"decompositions.csv",index=False)
    report = dict(n=len(labels),structure_possible=frame.molecule_id.nunique(),
                  with_measured_parent=frame.loc[frame.parent_adducts.ne(""),"molecule_id"].nunique(),
                  with_protonated_or_deprotonated_parent=frame.loc[frame.parent_adducts.str.contains(
                      "[M+H]+",regex=False)|frame.parent_adducts.str.contains("[M-H]-",regex=False),"molecule_id"].nunique())
    (args.out/"coverage.json").write_text(json.dumps(report,indent=2), encoding="utf-8")
    print(report)


if __name__=="__main__":
    main()
