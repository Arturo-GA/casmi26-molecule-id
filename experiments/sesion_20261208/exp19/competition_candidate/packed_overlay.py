"""Run the frozen Exp19 policy directly against compact, precomputed public profiles."""
from collections import Counter
import os
from pathlib import Path

import numpy as np
import pandas as pd


def load_bank(folder, parent, runtime, require_complete):
    import json
    manifest=json.loads((folder/"bank.json").read_bytes())
    if require_complete and not manifest["complete_original_catalogue"]:
        raise ValueError("Release requires complete parent catalogue")
    if any(runtime["digest"](folder/name)!=v for name,v in manifest["sha256"].items()):
        raise ValueError("Compact parent spectra do not match the bank manifest")
    def array(name):
        return np.load(folder/f"{name}.npy",mmap_mode="r",allow_pickle=False)
    attempted,offset=array("attempted"),array("offset")
    valid=np.diff(offset)>0
    if (len(parent.mass)!=len(attempted) or len(valid)!=len(attempted) or (valid & ~attempted).any()
            or (require_complete and not np.array_equal(attempted,np.diff(parent.offset)>0))):
        raise ValueError("Parent spectra misaligned in compact bank")
    bank=runtime["Catalogue"](parent.mass,parent.smiles,offset,array("mz_centi").astype(np.float64)/100,array("weights"))
    return bank,valid,attempted


def apply_packed(base,queries,bank,valid,attempted,runtime,isdb,choices,status,isdb_ranked):
    usable={mid:queries[mid] for mid,rows in choices.items() if valid[rows].all()}
    raw=runtime["rank_source"](usable,{"pos":bank})
    if raw.groupby("molecule_id").size().to_dict()!={mid:len(choices[mid]) for mid in usable}:
        raise ValueError("Packed scorer truncated a usable window")
    fresh=runtime["by_identity"](raw)
    leaders=runtime["leaders"](fresh)
    heads={mid:isdb[mid]["smiles"] for mid in leaders.keys()&isdb.keys()
           if leaders[mid]["metric_key"]==isdb[mid]["metric_key"]}
    shared=runtime["consensus"](isdb_ranked,fresh)
    shared["key"]=shared.smiles.map(runtime["canonical"])
    tails={}
    for mid,frame in shared.sort_values(["rank","key"]).groupby("molecule_id"):
        tails[mid]=[list(zip(g.key,g.smiles,strict=True)) for _,g in frame.groupby("rank")]
    final,changes=runtime["promote"](base,heads,tails)
    for mid in choices:
        status[mid]=("incomplete_fresh_profiles" if mid not in usable else
                     "no_unique_fresh_leader" if mid not in leaders else
                     "agreement" if mid in heads else "leader_disagreement")
    counts=dict(queries=len(queries),selected=len(choices),complete=len(usable),changed=len(changes),
                selected_rows=sum(map(len,choices.values())),missing_work=sum(not attempted[rows].all() for rows in choices.values()),
                status=dict(Counter(status.values())))
    return final,counts


def verify(mode):
    import json
    import sys
    from build import HERE,ROOT,digest,runtime_modules
    os.environ.setdefault("NUMBA_CACHE_DIR",str(HERE.parent/"bank_numba_cache"))
    sys.path.insert(0,str(HERE.parent))
    from prepare import BANK,blind_queries
    from check_parity import BASE
    runtime=dict(__name__="exp19_packed_runtime",__file__=str(HERE/"runtime.py"))
    exec(compile(runtime_modules()["runtime.py"],"runtime.py","exec"),runtime)
    parent=runtime["metadata"](BANK)
    pack=HERE.parent/"catalogue_cache"/f"bank_{mode}"
    bank,valid,attempted=load_bank(pack,parent,runtime,mode=="full")
    summary={}
    raw=HERE.parent/"run/blind"
    frozen=json.loads((raw/"prediction_freeze.json").read_bytes())
    for panel,folder in BASE.items():
        csv=folder/"replay_ranked.csv"
        assert digest(csv)==json.loads((folder/"replay_audit.json").read_bytes())["final_sha"]
        queries,_=blind_queries(panel)
        frame=pd.read_csv(csv,keep_default_na=False,dtype=str)
        # The original ISDB ranks have their own independent frozen exact-window check.
        # Exercise bank scoring and the merge with the same input ranks without re-reading LOTUS.
        idx=raw/panel/"isdb_ranked.parquet"
        assert digest(idx)==frozen["panels"][panel]["files"][idx.name]
        ranked=pd.read_parquet(idx)
        isdb=runtime["leaders"](ranked)
        top=ranked[ranked.score.gt(0)&ranked.rank_high.le(5)]
        tail_keys={mid:set(g.metric_key) for mid,g in top.groupby("molecule_id")}
        choices,status=runtime["select"](queries,isdb,parent,runtime["base_keys"](frame,True),tail_keys)
        out,stats=apply_packed(frame,queries,bank,valid,attempted,runtime,isdb,choices,status,ranked)
        expected=HERE/"parity"/f"{panel}_head_tail.csv"
        assert out.to_csv(index=False,lineterminator="\n").encode()==expected.read_bytes()
        summary[panel]=dict(**stats,output_sha256=digest(expected))
        print(panel,summary[panel],flush=True)
    result=dict(mode=mode,bank=digest(pack/"bank.json"),code=digest(Path(__file__)),panels=summary)
    (pack/"submission_parity.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__=="__main__":
    import sys
    verify(sys.argv[1])
