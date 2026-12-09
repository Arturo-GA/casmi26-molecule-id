"""Check uncertainty of the published secondary blend and compare paired donor controls."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/"exp23"))
from scaffold_sensitivity import family


def rr(v):
    return 1/v if v else 0.


def main():
    ranks=json.loads((HERE/"results.json").read_bytes())["rows"]
    rows=[]
    for panel,labels in (("ciead","exp03/panel/ciead"),("myco","exp07/myco_panel"),("rypar","exp03/panel")):
        ref={r["molecule_id"]:family(r["smiles"]) for r in json.loads((ROOT/labels/"labels.json").read_bytes())}
        for r in ranks[panel]:
            obs=rr(r["arms"]["real_blend_0.75"])
            rows.append(dict(mid=r["mid"],panel=panel,family=ref[r["mid"]],donor_ok=bool(r["donor_views"]),
                             real_base=obs-rr(r["base"]),real_donor=obs-rr(r["arms"]["donor_blend_0.75"])))
    frame=pd.DataFrame(rows)
    out={}
    for mode,df in (("real_base",frame),("real_donor",frame[frame.donor_ok])):
        group=df.groupby("family")[mode].agg(["sum","size"])
        draws=np.random.default_rng(74).integers(0,len(group),size=(12000,len(group)))
        means=group["sum"].to_numpy()[draws].sum(axis=1)/group["size"].to_numpy()[draws].sum(axis=1)
        out[mode]=dict(n=len(df),families=len(group),delta=df[mode].mean(),ci95=np.quantile(means,[.025,.975]).tolist(),
                       improved=int((df[mode]>0).sum()),worsened=int((df[mode]<0).sum()),
                       by_source=df.groupby("panel")[mode].mean().to_dict(),
                       without_source={p:df.loc[df.panel.ne(p),mode].mean() for p in ranks})
    (HERE/"blend_sensitivity.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(out)


if __name__=="__main__":
    main()
