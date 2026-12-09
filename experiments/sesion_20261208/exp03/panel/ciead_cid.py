"""Import the measured CID records from the university CIeaD archive."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from zipfile import ZipFile

import pandas as pd
import unicodedata

ROOT = Path(__file__).resolve().parent / "raw/ciead"
PROTON = 1.00727646662


def name_key(value):
    normalized = unicodedata.normalize("NFC",str(value))
    return " ".join("".join(c for c in normalized if unicodedata.category(c)!="Cf").casefold().split())


def records(f):
    tail=b""
    while True:
        data=f.read(4*1024**2)
        if not data:
            if tail.strip():
                raise ValueError("SDF terminator absent")
            break
        buf=(tail+data).split(b"$$$$")
        tail=buf.pop()
        for entry in buf:
            yield entry


def parse(entry):
    sections=re.split(br"(?m)^>\s+<([^>\r\n]+)>[^\r\n]*\r?\n",entry)
    return dict(zip(sections[1::2],(v.strip() for v in sections[2::2]),strict=True))


def extract():
    archive=ROOT/"Library .sdf.zip"
    chosen={}
    counts=Counter()
    with ZipFile(archive) as zipfile:
        for mode,tag,sgn in (("Pos","[M+H]+",1),("Neg","[M-H]-",-1)):
            with zipfile.open(f"Library .sdf/{mode} CID Library.sdf") as member:
                for i,entry in enumerate(records(member),1):
                    counts["cid_records"]+=1
                    fields=parse(entry)
                    text=lambda k:fields[k].decode("cp1252","replace").strip()
                    name=text(b"NAME")
                    if text(b"ION MODE") != mode[0].upper():
                        counts["other_record_polarity"]+=1
                        continue
                    ce=float(fields[b"COLLISION ENERGY"])
                    if ce not in (sgn*30,sgn*40):
                        counts["non_cid_setting"]+=1
                        continue
                    identity=name_key(name),tag
                    mz=float(fields[b"PRECURSOR M/Z"])
                    mass=float(fields[b"MONOISOTOPIC MASS"])
                    if abs((mz-sgn*PROTON)-mass)>mass*50e-6:
                        counts["adduct_unconfirmed"]+=1
                        continue
                    order=abs(abs(ce)-30),i
                    if identity in chosen and chosen[identity][0]<=order:
                        continue
                    peaks=[list(map(float,l.split())) for l in fields[b"MASS SPECTRAL PEAKS"].splitlines() if l.strip()]
                    if len(peaks)!=int(fields[b"NUM PEAKS"]) or any(len(p)!=2 for p in peaks):
                        raise ValueError("Source peak count mismatch")
                    positive=sorted((m,v) for m,v in peaks if m>0 and v>0)
                    if not any(m < mz-1.5 for m,_ in positive):
                        counts["no_product_ion"]+=1
                        continue
                    source_id=f"CIeaD:{mode}CID:{i:06d}"
                    chosen[identity]=(order,dict(name=name,source_id=source_id,adduct=tag,precursor=mz,
                        monoisotopic_mass=mass,formula=text(b"FORMULA"),instrument="QTOF",
                        collision_energy=str(ce),origin="CIeaD phytochemical reference standard",
                        mz=[m for m,_ in positive],intensity=[v for _,v in positive]))
    with (ROOT/"spectra_by_name.jsonl").open("w",encoding="utf-8") as f:
        for identity in sorted(chosen):
            f.write(json.dumps(chosen[identity][1],separators=(",",":"))+"\n")
    counts["selected_name_polarity"]=len(chosen)
    counts["selected_names"]=len({item[0] for item in chosen})
    print(dict(counts))
    (ROOT/"import_counts.json").write_text(json.dumps(counts,indent=2))


def join(crosswalk,name_column,smiles_column):
    from rdkit import Chem,RDLogger
    from rdkit.Chem import Descriptors,rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    if crosswalk.suffix==".jsonl":
        x=pd.read_json(crosswalk,lines=True)
    else:
        x=pd.read_csv(crosswalk) if crosswalk.suffix==".csv" else pd.read_parquet(crosswalk)
    lookup={}
    for name,g in x.groupby(x[name_column].map(name_key)):
        values=g[smiles_column].dropna().unique()
        if len(values)!=1:
            continue
        mol=Chem.MolFromSmiles(values[0])
        if mol is None or len(Chem.GetMolFrags(mol))!=1 or Chem.GetFormalCharge(mol)!=0:
            continue
        lookup[name]=values[0],Descriptors.ExactMolWt(mol),rdMolDescriptors.CalcMolFormula(mol)
    counts=Counter()
    with (ROOT/"spectra_by_name.jsonl").open(encoding="utf-8") as src,(ROOT/"cid.jsonl").open("w",encoding="utf-8") as dst:
        for line in src:
            scan=json.loads(line)
            item=lookup.get(name_key(scan["name"]))
            if item is None:
                counts["no_unambiguous_neutral_structure"]+=1
                continue
            smiles,mass,formula=item
            if abs(mass-scan["monoisotopic_mass"])>mass*10e-6 or formula!=scan["formula"]:
                counts["structure_mismatch"]+=1
                continue
            counts["linked_spectra"]+=1
            scan["smiles"]=smiles
            dst.write(json.dumps(scan,separators=(",",":"))+"\n")
    print(dict(counts))
    (ROOT/"join_counts.json").write_text(json.dumps(counts,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--crosswalk",type=Path)
    p.add_argument("--name-column",default="name")
    p.add_argument("--smiles-column",default="smiles")
    args=p.parse_args()
    if args.crosswalk:
        join(args.crosswalk,args.name_column,args.smiles_column)
    else:
        extract()
