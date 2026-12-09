"""Score all mass-compatible ring combinations with spectrum-to-fingerprint logits."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/"exp36"),str(ROOT/"baseline")]
from generate import join
from rank import PANELS, matching_parts, sha
import score_fpnet as spec

BITS=np.load(spec.BITS)


@lru_cache(12000)
def encoded(a,b):
    s=join(a,b)
    fp=spec.chem.raw_fingerprint(s)
    if fp is None:
        raise ValueError("Generated graph has no FPNet fingerprint")
    return s, np.flatnonzero(fp[BITS]).astype(np.uint16)


def logits(panel):
    output=HERE/f"{panel}_logits.npz"
    folder=ROOT/PANELS[panel][0]
    query=folder/"blind/casmi_blind_panel.parquet"
    metadata=HERE/f"{panel}_logits.json"
    deps={"query":sha(query),"weights":sha(spec.CHECKPOINT),"bits":sha(spec.BITS)}
    if output.exists() and metadata.exists():
        stamp=json.loads(metadata.read_bytes())
        assert stamp["deps"]==deps and sha(output)==stamp["output"]
        archive=np.load(output)
        return dict(zip(archive["ids"],archive["values"],strict=True))
    scans=pd.read_parquet(query)
    bank=spec.load_bank()
    result={}
    for mid,g in scans.groupby("molecule_id"):
        single,merged=spec.view_items(g)
        result[mid]=(bank.logits(single).mean(0)+bank.logits(merged).mean(0))*.5
    np.savez_compressed(output,ids=list(result),values=np.stack(list(result.values())))
    metadata.write_text(json.dumps(dict(deps=deps,output=sha(output))),encoding="utf-8")
    return result


def work(item):
    mid,candidates,real,donor,rivals=item
    output=[]
    for a,b,_,_,_,prior,seen in candidates:
        s,inds=encoded(a,b)
        output.append((s,float(np.sum(real[inds],dtype=np.float64)),
                       float(np.sum(donor[inds],dtype=np.float64)) if donor is not None else None,prior,seen))
    if not output:
        return mid,{},[]
    ranked={}
    for channel,index,logit in (("real",1,real),("donor",2,donor)):
        if logit is None:
            continue
        ordered=sorted(output,key=lambda r:(-r[index],-r[3],r[0]))
        choices=[dict(smi=r[0],score=r[index],source="rings",seen=r[4]) for r in ordered[:12]]
        for s in rivals:
            norm=spec.chem.standardize_smiles(s)
            fp=spec.chem.raw_fingerprint(norm) if norm else None
            if fp is not None:
                inds=np.flatnonzero(fp[BITS])
                choices.append(dict(smi=s,score=float(np.sum(logit[inds],dtype=np.float64)),source="base",seen=None))
        ranked[channel]=choices
    return mid,ranked,output


def run():
    import torch
    torch.set_num_threads(2)
    meta=json.loads((ROOT/"exp36/freeze.json").read_bytes())
    assert sha(ROOT/"exp36/library.json")==meta["library"]
    lookup=matching_parts(json.loads((ROOT/"exp36/library.json").read_bytes()))
    manifest={"protocol":sha(HERE/"PROTOCOL.md"),"code":sha(__file__),"exp36":sha(ROOT/"exp36/freeze.json"),"panels":{}}
    with ProcessPoolExecutor(max_workers=4) as workers:
        for panel,(_,replay) in PANELS.items():
            blind=ROOT/"exp36"/f"{panel}_blind.json"
            assert sha(blind)==meta["panels"][panel]["output"]
            queries=json.loads(blind.read_bytes())
            base=ROOT/replay/"replay_ranked.csv"
            assert sha(base)==json.loads((base.parent/"replay_audit.json").read_bytes())["final_sha"]
            native=pd.read_csv(base,keep_default_na=False).set_index("molecule_id").smiles
            encoded_queries=logits(panel)
            jobs=[]
            for mid,row in queries.items():
                pairs=lookup(row["mass"])
                assert len(pairs)==row["pairs"]
                jobs.append((mid,pairs,encoded_queries[mid],encoded_queries.get(row["donor_id"]),native[mid].split(";")[:3]))
            shortlisted,all_scored={},[]
            for mid,choices,rows in workers.map(work,jobs,chunksize=4):
                shortlisted[mid]=choices
                all_scored.extend((mid,*v) for v in rows)
            ranks=HERE/f"{panel}_ranks.parquet"
            pd.DataFrame(all_scored,columns=["molecule_id","smiles","score","donor","prior","seen"]).to_parquet(ranks,index=False)
            output=HERE/f"{panel}_short.json"
            output.write_text(json.dumps(shortlisted,separators=(",",":")),encoding="utf-8")
            manifest["panels"][panel]=dict(ranks=sha(ranks),short=sha(output),base=sha(base),
                                           logits=sha(HERE/f"{panel}_logits.npz"),pairs=len(all_scored))
            print(panel,len(all_scored),flush=True)
    (HERE/"shortlist_freeze.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__=="__main__":
    os.environ.setdefault("OMP_NUM_THREADS","1")
    run()
