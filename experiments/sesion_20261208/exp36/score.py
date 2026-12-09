"""Compare sealed ring recombinations to two native replays and audit the structural ceiling."""
import json

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from generate import HERE, ROOT, join, split_smiles
from rank import PANELS, sha
from compare import apply, key, rank, summarize


def score():
    freeze=json.loads((HERE/"freeze.json").read_bytes())
    pack=json.loads((HERE/"library.json").read_bytes())
    assert freeze["library"]==sha(HERE/"library.json") and freeze["protocol"]==sha(HERE/"PROTOCOL.md")
    left={v[0] for v in pack["left"]}
    right={v[0] for v in pack["right"]}
    observed={tuple(v) for v in pack["seen"]}
    results={}
    for panel,(source,replay) in PANELS.items():
        path=HERE/f"{panel}_blind.json"
        source,replay=ROOT/source,ROOT/replay
        expected=json.loads((replay/"replay_audit.json").read_bytes())
        assert freeze["panels"][panel]["output"]==sha(path)
        assert freeze["panels"][panel]["input"]==expected["query_sha"]==sha(source/"blind/casmi_blind_panel.parquet")
        assert sha(replay/"replay_ranked.csv")==expected["final_sha"]
        predictions=json.loads(path.read_bytes())
        ref=json.loads((ROOT/"exp23"/f"{panel}_blind.json").read_bytes())
        labels=pd.read_json(source/"labels.json").set_index("molecule_id")
        base=pd.read_csv(replay/"replay_ranked.csv",keep_default_na=False)
        native=pd.read_parquet(replay/"frozen_candidate_evidence.parquet",columns=["smiles","metric_key"])
        known=dict(zip(native.smiles,native.metric_key))
        rows=[]
        for mid,ss in base.itertuples(index=False):
            p=predictions[mid]
            original=[known[s] if s in known else key(s) for s in ss.split(";") if s]
            target=labels.at[mid,"truth_metric_key"]
            parts=split_smiles(labels.at[mid,"smiles"])
            present=novel=False
            if parts and parts[0] in left and parts[1] in right and p["mass"] is not None:
                raw=join(parts[0],parts[1])
                exact=Descriptors.ExactMolWt(Chem.MolFromSmiles(raw))
                present=key(raw)==target and abs(exact-p["mass"])<=p["mass"]*1e-5
                novel=present and (parts[0],parts[1]) not in observed
            for comparator,lst in (("base",original),("ice",apply(original,ref[mid],"ice_tail"))):
                for arm in ("real","donor","mass_only"):
                    pred=p[arm]
                    k=key(pred["smiles"]) if pred else None
                    final=lst[:24]+[k] if k and k not in lst else lst
                    rows.append(dict(molecule_id=mid,name=labels.at[mid,"name"],comparator=comparator,arm=arm,
                              original_rank=rank(lst,target),final_rank=rank(final,target),insertions=int(lst!=final),
                              generated_truth=present,novel_truth=novel,exact=target==k,proposed=bool(pred),
                              winner_novel=bool(pred and not pred["seen"]),ties=pred["indistinguishable"] if pred else 0))
        df=pd.DataFrame(rows)
        df.to_csv(HERE/f"{panel}_pairs.csv",index=False)
        results[panel]={}
        for (base_name,arm),g in df.groupby(["comparator","arm"]):
            stats=summarize(g)
            stats.update(proposed=int(g.proposed.sum()),exact=int(g.exact.sum()),
                         novel_proposals=int(g.winner_novel.sum()),multiple_best=int(g.ties.gt(1).sum()),
                         missed_generated=g[g.original_rank.eq(0)&g.generated_truth].name.tolist(),
                         missed_novel=g[g.original_rank.eq(0)&g.novel_truth].name.tolist(),
                         rescues=g[g.original_rank.eq(0)&g.final_rank.gt(0)].name.tolist(),
                         losses=g[g.original_rank.gt(0)&g.final_rank.eq(0)].name.tolist())
            results[panel].setdefault(base_name,{})[arm]=stats
        print(panel,[(a,r["exact"],r["rescued"],r["lost"]) for a,r in results[panel]["ice"].items()],flush=True)
    (HERE/"results.json").write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding="utf-8")


if __name__=="__main__":
    score()
