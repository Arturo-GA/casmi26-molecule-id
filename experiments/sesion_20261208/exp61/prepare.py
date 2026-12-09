"""Freeze formula hypotheses, common-adduct queries, and a mass-matched donor before lookup."""
from collections import Counter
from functools import lru_cache
from hashlib import blake2b,file_digest
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors,rdMolDescriptors

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PANELS={"rypar":"exp03/panel","ciead":"exp03/panel/ciead","myco":"exp07/myco_panel","mfsa":"exp29"}
ADDUCT={"neg":"[M-H]-","pos":"[M+H]+"}
PROTON=1.0072764666
sys.path.insert(0,str(ROOT/"exp03"))
from evaluate_rescues import key


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


@lru_cache(None)
def formula(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is not None and Chem.GetFormalCharge(mol)==0 and len(Chem.GetMolFrags(mol))==1:
        return rdMolDescriptors.CalcMolFormula(mol),Descriptors.ExactMolWt(mol)
    return None,None


def read(path):
    return json.loads(path.read_bytes())


def lists(panel):
    if panel!="mfsa":
        p=ROOT/"exp19/competition_candidate/parity"/f"{panel}_head_tail.csv"
        expected=read(ROOT/"exp49/wide"/f"{panel}_lists.json")
        rows=pd.read_csv(p,keep_default_na=False).set_index("molecule_id").smiles
        return {k:v.split(";") for k,v in rows.items()},expected,p
    p=ROOT/"exp49/mfsa/decisions.json"
    expected=read(p)["native"]
    rows=pd.read_csv(ROOT/"exp29/local_control/full1_pool_top25.csv").smiles
    extras=read(ROOT/"exp29/exp19_full/heads.json").values()
    tail=pd.read_parquet(ROOT/"exp29/exp19_full/tails.parquet").smiles
    unique={s for v in rows for s in v.split(";") if s} | set(extras) | set(tail)
    by_key={key(s):s for s in sorted(unique)}
    return {k:[by_key[v] for v in vs] for k,vs in expected.items()},expected,p


def run():
    results={}
    seals={}
    for panel,folder in PANELS.items():
        records,expected,base=lists(panel)
        src=ROOT/folder/"blind/casmi_blind_panel.parquet"
        data=pd.read_parquet(src)
        sig=sha(src)
        assert sig==read(src.parent/"blind_manifest.json")["sha256"]
        selected={}
        order=sorted(records,key=lambda k:blake2b(("61:"+k).encode(),digest_size=12).digest())
        by_id=dict(tuple(data.groupby("molecule_id")))
        for mid in order:
            views=by_id[mid]
            smi=records[mid]
            assert [key(s) for s in smi[:3]]==expected[mid][:3]
            f=[formula(s) for s in smi[:3]]
            picks=[v for v,n in Counter(t[0] for t in f if t[0]).items() if n>=2]
            if len(picks)!=1:
                continue
            target=picks[0]
            mass=next(m for t,m in f if t==target)
            accepted=False
            for sign in ("neg","pos"):
                rows=views[views.adduct.eq(ADDUCT[sign])]
                if rows.empty:
                    continue
                obs=float(rows.precursor_mz.median())+(PROTON if sign=="neg" else -PROTON)
                if abs(obs-mass)<=max(.003,abs(mass)*15e-6):
                    selected[mid]=dict(formula=target,neutral_mass=obs,sign=sign,base=expected[mid],
                                       smiles=smi,views=len(rows))
                    accepted=True
                    break
            if accepted and len(selected)==8:
                break
        for mid,r in selected.items():
            # Use every eligible experimental view in the source as donor pool, without labels.
            rank=[]
            for other,g in by_id.items():
                if other==mid:
                    continue
                rr=g[g.adduct.eq(ADDUCT[r["sign"]])]
                if rr.empty:
                    continue
                m=float(rr.precursor_mz.median())+(PROTON if r["sign"]=="neg" else -PROTON)
                if abs(m-r["neutral_mass"])>.03:
                    rank.append((abs(m-r["neutral_mass"]),other))
            r["donor"]=min(rank)[1] if rank else None
        results[panel]=selected
        seals[panel]=dict(query=sig,base=sha(base),count=len(selected),modes=dict(Counter(r["sign"] for r in selected.values())))
    out=HERE/"cohort.json"
    out.write_text(json.dumps(results,indent=2),encoding="utf8")
    (HERE/"freeze.json").write_text(json.dumps(dict(selection=sha(out),protocol=sha(HERE/"PROTOCOL.md"),
        code=sha(Path(__file__)),panels=seals),indent=2),encoding="utf8")
    print(seals,flush=True)


if __name__=="__main__":
    run()
