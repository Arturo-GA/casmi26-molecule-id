"""Explain the development-panel retrieval ceiling for each newly constructible miss."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"exp36"))
from generate import CO,PROTON,join,split_smiles
from rank import intensity,matching_parts,views


def audit():
    panel="rypar"
    pairs=pd.read_csv(ROOT/"exp36"/f"{panel}_pairs.csv")
    selected=pairs[(pairs.comparator=="ice")&(pairs.arm=="real")&pairs.novel_truth&(pairs.original_rank==0)]
    targets=pd.read_json(ROOT/"exp03/panel/labels.json").set_index("molecule_id")
    spectra=pd.read_parquet(ROOT/"exp03/panel/blind/casmi_blind_panel.parquet")
    ranking=pd.read_parquet(HERE/f"{panel}_ranks.parquet")
    get=matching_parts(json.loads((ROOT/"exp36/library.json").read_bytes()))
    rows=[]
    for row in selected.itertuples():
        mid=row.molecule_id
        mass,scans=views(spectra[spectra.molecule_id==mid])
        @lru_cache(None)
        def score(fa,fb,sat):
            a=[(1,fa+PROTON),(-1,fa-PROTON)]
            b=[(-1,fb-PROTON)]
            if sat:
                b.append((1,fb+CO-1.00782503223-.00054858))
            return max((np.sqrt(intensity(scans,pa,ma)*intensity(scans,pb,mb)) for pa,ma in a for pb,mb in b
                        if pa!=pb or abs(ma-mb)>max(.003,ma*1e-5)+max(.003,mb*1e-5)),default=0.)
        smi=targets.at[mid,"smiles"]
        ta,tb,*_=split_smiles(smi)
        truth=join(ta,tb)
        candidates={}
        for a,b,fa,fb,sat,_,_ in get(mass):
            candidates[join(a,b)]=score(fa,fb,sat)
        fp=ranking[ranking.molecule_id==mid].set_index("smiles").score
        assert set(candidates)==set(fp.index) and truth in candidates
        physical=pd.Series(candidates).reindex(fp.index)
        value=physical.at[truth]
        stronger=physical.gt(value+1e-8)
        equal=physical.sub(value).abs().le(1e-8)
        result=dict(molecule_id=mid,name=row.name,candidates=len(candidates),two_fragment_support=bool(value>0),
               more_ring_support=int(stronger.sum()),same_ring_support=int(equal.sum()),
               fp_rank=int(fp.gt(fp.at[truth]).sum())+1,fp_rank_within_tie=int((equal&fp.gt(fp.at[truth])).sum())+1,
               rank_rda_then_fp=int(stronger.sum())+int((equal&fp.gt(fp.at[truth])).sum())+1)
        rows.append(result)
    pd.DataFrame(rows).to_csv(HERE/"rypar_novel_diagnostics.csv",index=False)
    print(pd.DataFrame(rows).drop(columns="molecule_id").to_string(index=False))


if __name__=="__main__":
    audit()
