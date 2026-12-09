"""Evaluate two distinct FRNet checkpoints on identical graphs, spectra and candidates."""

import ast
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "exp64/numba_cache"))
sys.path.insert(0, str(ROOT / "exp53"))
import replicate as old
sys.path.insert(0, str(ROOT / "exp68"))
from head import guards

SOURCE = ROOT / "research_wide/leaders_1208/above_0531/fr62"


def blend_fn():
    path = SOURCE / "harmonized_fr_blend.py"
    env = dict(np=np, Sequence=Sequence, Optional=Optional, List=List, Dict=Dict, Any=Any, Tuple=Tuple,
               DEFAULT_W=.75, MAX_W=1., MAX_CANDIDATES=25, FRNET_MAX_PROMOTE_RANK=3,
               get_canonical_inchikey14=lambda k:k)
    nodes = [n for n in ast.parse(path.read_text(encoding="utf8")).body if isinstance(n,ast.FunctionDef)
             and n.name in {"_zscore", "_dedup_cap", "blend_apex_with_frnet"}]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"),env)
    return env["blend_apex_with_frnet"]


def top(values, keys):
    pairs = [(v,k) for v,k in zip(values, keys) if v is not None]
    if len(pairs) != len(keys) or not pairs:
        return
    pairs.sort(reverse=True)
    if len(pairs) == 1 or pairs[0][0] > pairs[1][0] + 1e-7:
        return pairs[0][1]


def transplant(native, donated):
    observations = []
    for i,r in enumerate(native):
        same = [v for v in donated if v["adduct"] == r["adduct"]]
        if not same:
            return []
        d = same[i % len(same)]
        observations.append(dict(r, mz=d["mz"], it=d["it"]))
    return observations


def main():
    torch.set_num_threads(2)
    scope, ff, nets, _ = old.notebook_functions()
    assert len(nets)==1
    model_file = SOURCE / "fr_model.pt"
    assert old.sha(model_file) == "21f70d461564a1db09ce7e181a138538b8efcef2f05c67050f042c607560ff7e"
    for f in ("model.py","fragfeat.py"):
        assert old.sha(SOURCE/f) == old.sha(ROOT/"exp53/assets"/f)
    new = torch.load(model_file, map_location="cpu", weights_only=True)
    state = nets[0].state_dict()
    assert set(state) == set(new["state"]) and all(not torch.equal(v,new["state"][k]) for k,v in state.items())
    other = type(nets[0])(d=new["args"]["d"], layers=new["args"]["layers"], no_frag=new["args"]["no_frag"])
    other.load_state_dict(new["state"],strict=True)
    networks = [nets[0],other.eval()]
    protected = guards()
    baseline = ROOT / "exp64/blind.json"
    assert old.sha(baseline)==old.read(baseline.with_name("freeze.json"))["blind"]
    current = old.read(baseline)
    policy = blend_fn()
    stamps = {}
    for panel,records in current.items():
        q,slists,_,donors = old.original(panel)
        views = scope["_f3_spectra"](pd.read_parquet(q))
        bank = {}
        hashes = dict(base=old.sha(baseline), spectra=old.sha(q), weights=old.sha(model_file),
                      protocol=old.sha(HERE/"PROTOCOL.md"), code=old.sha(Path(__file__)))
        for channel in ("fresh","isdb"):
            f = ROOT/"exp19/run/blind"/panel/(channel+"_ranked.parquet")
            hashes[channel] = old.sha(f)
            df = pd.read_parquet(f)
            keep = df[df["rank_high"].le(5) & df.score.gt(0)]
            for mid,g in keep.groupby("molecule_id"):
                bank.setdefault(mid,{}).update(zip(g.metric_key,g.smiles))
        replay = pd.read_csv(ROOT/old.PANELS[panel][1]/"replay_ranked.csv",keep_default_na=False).set_index("molecule_id").smiles
        dest = HERE/(panel+"_blind.json")
        if dest.exists() and old.read(dest)["hashes"] == hashes:
            stamps[panel] = old.sha(dest)
            continue
        outputs = {}
        for mid,native in records.items():
            base = native["actual"]["frnet_ice_tail"]
            lookup = {old.official(s):s for s in slists[mid]+[s for s in replay[mid].split(";") if s]}
            extra = bank.get(mid,{})
            lookup.update(extra)
            keys = list(base) + sorted(set(extra) - set(base))
            smiles = [lookup[k] for k in keys]
            assert all(old.official(s)==k for s,k in zip(smiles,keys))
            d = transplant(views[mid],views.get(donors.get(mid),[]))
            entry = dict(base=base, extras=keys[len(base):], donor=donors.get(mid), donor_views=len(d),
                         protected=mid in protected, arms={})
            for origin, spectra in (("real", views[mid]), ("donor",d)):
                scores=[[],[]]
                for start in range(0,len(smiles),8):
                    logits,_,_ = scope["_f3_score_list"](ff,networks,spectra,smiles[start:start+8])
                    for j, arr in enumerate(logits):
                        scores[j].extend(float(v) if np.isfinite(v) else None for v in arr)
                decisions={}
                full = [top(arr,keys) for arr in scores]
                inside = [top(arr[:len(base)],base) for arr in scores]
                for j,tag in enumerate(("clean","original","consensus")):
                    first = inside[j] if j<2 else inside[0] if inside[0]==inside[1] else None
                    extra_top = full[j] if j<2 else full[0] if full[0]==full[1] else None
                    decisions[tag] = dict(head=first if mid not in protected and first in base[1:3] else None,
                                          tail=extra_top if extra_top in entry["extras"] else None)
                for weight in (0.,.75):
                    new_order, _ = policy(base,scores[1][:len(base)],W=weight)
                    assert set(new_order)==set(base) and new_order[0]==base[0]
                    decisions["blend_"+str(weight)] = new_order
                entry["arms"][origin] = dict(scores=scores, choices=decisions)
            outputs[mid] = entry
        dest.write_text(json.dumps(dict(hashes=hashes,rows=outputs)),encoding="utf8")
        stamps[panel]=old.sha(dest)
        print(panel,len(outputs),flush=True)
    (HERE/"freeze.json").write_text(json.dumps(stamps,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
