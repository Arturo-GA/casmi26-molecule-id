"""Document how often the chemistry of the MFSA validation panel occurs in public Enveda examples."""
import json
from pathlib import Path
import sys

import pandas as pd
import pyarrow.parquet as pq

from challenge import HERE, ROOT, first, save
sys.path.insert(0,str(ROOT/"exp23"))
from scaffold_sensitivity import family


def run():
    src=Path(r"C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\data\train.parquet")
    fields=["inchikey14","normalized_smiles","molecular_formula","adduct","ingest_lib"]
    data=pq.read_table(src,columns=fields,filters=[("ingest_lib","=","enveda-np-examples")]).to_pandas()
    labeled=first.read(ROOT/"exp29/labels.json")
    mfsa_families={family(r["smiles"]) for r in labeled}
    mfsa_formulas={first.formula(r["smiles"])[0] for r in labeled}
    bounds=[first.formula(r["smiles"])[1] for r in labeled]
    result={}
    rows=[]
    for raw,group in data.groupby("inchikey14"):
        s=group.normalized_smiles.iloc[0]
        f,m=first.formula(s)
        modes=set(group.adduct)
        if m is None:
            fits=False
        else:
            fits=min(bounds)<=m<=max(bounds)
        rows.append(dict(raw=raw,scaffold=family(s) in mfsa_families,
                         formula=f in mfsa_formulas, mass_range=fits,
                         has_neg="[M-H]-" in modes, has_pos="[M+H]+" in modes))
    frame=pd.DataFrame(rows)
    result=dict(public_identities=len(frame), spectra=len(data), mfsa_identities=len(labeled), mfsa_generic_scaffolds=len(mfsa_families),
                mfsa_formulas=len(mfsa_formulas),neutral_mass_range=[min(bounds),max(bounds)],
                public_shared_scaffold=int(frame.scaffold.sum()), public_shared_formula=int(frame.formula.sum()),
                public_in_mass_range=int(frame.mass_range.sum()), public_in_mass_range_negative=int((frame.mass_range&frame.has_neg).sum()),
                public_negative=int(frame.has_neg.sum()), labels_sha256=first.sha(ROOT/"exp29/labels.json"))
    save(HERE/"public_scope.json",result)
    print(result)


if __name__=="__main__":
    run()
