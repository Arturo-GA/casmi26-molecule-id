"""Measure whether the frozen combined arm's gain depends on one source or chemical family."""
from hashlib import file_digest
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"exp23"))
from scaffold_sensitivity import family


def run():
    source=HERE/"paired.csv"
    pairs=pd.read_csv(source)
    label={}
    for p in ("exp03/panel","exp03/panel/ciead","exp07/myco_panel"):
        for r in json.loads((ROOT/p/"labels.json").read_bytes()):
            assert r["molecule_id"] not in label
            label[r["molecule_id"]]=family(r["smiles"])
    assert len(pairs)==len(label)==294 and pairs.mid.is_unique
    pairs["family"]=pairs.mid.map(label)
    assert pairs.family.notna().all()
    def rr(name):
        s=pairs[name]
        return (1/s.where((s>=1)&(s<=25),np.inf))
    real=rr("actual_frnet_ice_tail_rank")
    result={}
    for arm in ("baseline_rank","exp19_rank","actual_frnet_rank","donor_frnet_ice_tail_rank"):
        delta=real-rr(arm)
        blocks=delta.groupby(pairs.family).agg(["sum","size"])
        rng=np.random.default_rng(64)
        ids=rng.integers(len(blocks),size=(10000,len(blocks)))
        draws=blocks["sum"].to_numpy()[ids].sum(1)/blocks["size"].to_numpy()[ids].sum(1)
        largest=blocks["sum"].idxmax()
        result[arm]=dict(delta=float(delta.mean()), n_families=len(blocks), positive=int((blocks["sum"]>0).sum()),
            negative=int((blocks["sum"]<0).sum()), family_ci95=np.quantile(draws,[.025,.975]).tolist(),
            delta_equal_source_weight=float(delta.groupby(pairs.panel).mean().mean()),
            without_source={p:float(delta[pairs.panel.ne(p)].mean()) for p in sorted(pairs.panel.unique())},
            largest_family=largest, without_largest_family=float(delta[pairs.family.ne(largest)].mean()),
            largest_positive_cases=pairs.loc[delta.nlargest(4).index,"name"].tolist())
    with source.open("rb") as f:
        pin=file_digest(f,"sha256").hexdigest()
    (HERE/"scaffold_check.json").write_text(json.dumps(dict(paired_sha256=pin,summary=result),indent=2),encoding="utf8")
    print(result)


if __name__=="__main__":
    run()
