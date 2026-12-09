"""Check graph generation separately from correct structure selection."""
import json
import pandas as pd
from rdkit import Chem

from infer import HERE,ROOT,sha,PANELS,key
from library import extract,CORE,join
from compare import apply,rank,summarize


def evaluate():
    stamp=json.loads((HERE/"freeze.json").read_bytes())
    assert stamp["protocol"]==sha(HERE/"PROTOCOL.md") and stamp["code"]==sha(HERE/"infer.py")
    assert stamp["library"]==sha(HERE/"library.json")
    lib=json.loads((HERE/"library.json").read_bytes())
    cores={r[0]:i for i,r in enumerate(lib["cores"])}
    chains={r[0]:j for j,r in enumerate(lib["chains"])}
    seen={tuple(x) for x in lib["observed"]}
    report={}
    for panel,(source,replay) in PANELS.items():
        source,replay=ROOT/source,ROOT/replay
        path=HERE/f"{panel}_blind.json"
        assert sha(path)==stamp["panels"][panel]["output"]
        pred=json.loads(path.read_bytes())
        audit=json.loads((replay/"replay_audit.json").read_bytes())
        assert stamp["panels"][panel]["input"]==audit["query_sha"] and sha(replay/"replay_ranked.csv")==audit["final_sha"]
        labels=pd.read_json(source/"labels.json").set_index("molecule_id")
        base=pd.read_csv(replay/"replay_ranked.csv",keep_default_na=False)
        evidence=pd.read_parquet(replay/"frozen_candidate_evidence.parquet",columns=["smiles","metric_key"])
        mapped=dict(zip(evidence.smiles,evidence.metric_key))
        ref=json.loads((ROOT/"exp23"/f"{panel}_blind.json").read_bytes())
        rows=[]
        for mid,ss in base.itertuples(index=False):
            record=pred[mid]
            mol=Chem.MolFromSmiles(labels.at[mid,"smiles"])
            Chem.RemoveStereochemistry(mol)
            matches=mol.GetSubstructMatches(CORE)
            sites={matches[0][8],matches[0][10]} if len(matches)==1 else set()
            truth=labels.at[mid,"truth_metric_key"]
            generated=set()
            novel=False
            for atom,side,core in extract(mol):
                if atom not in sites or side not in chains or core not in cores or record["mass"] is None: continue
                i,j=cores[core],chains[side]
                if abs(lib["cores"][i][1]+lib["chains"][j][1]-record["mass"]) > record["mass"]*1e-5: continue
                assert key(join(core,side))==truth
                generated.add((i,j))
                novel |= (core,side) not in seen
            original=[mapped[s] if s in mapped else key(s) for s in ss.split(";") if s]
            for arm in ("real","donor"):
                res=record[arm]
                belongs={tuple(ij) for _,items in res["supported"] for ij in items}
                best={tuple(ij) for ij in res["best"]}
                for tag,lst in (("base",original),("ice",apply(original,ref[mid],"ice_tail"))):
                    vote=res["vote"]
                    final=lst[:24]+[vote] if vote and vote not in lst else lst
                    rows.append(dict(molecule_id=mid,name=labels.at[mid,"name"],comparator=tag,arm=arm,
                        original_rank=rank(lst,truth),final_rank=rank(final,truth),insertions=int(lst!=final),
                        generated=bool(generated),novel=novel,window=record["window"],supported=len(belongs),tied=len(best),
                        truth_supported=bool(belongs & generated),truth_in_best=bool(best & generated),
                        voted=bool(vote),exact=truth==vote))
        df=pd.DataFrame(rows)
        df.to_csv(HERE/f"{panel}_pairs.csv",index=False)
        report[panel]={}
        for (tag,arm),g in df.groupby(["comparator","arm"]):
            m=summarize(g)
            m.update(generated=int(g.generated.sum()),novel=int(g.novel.sum()),supported=int(g.truth_supported.sum()),
                     vote=int(g.voted.sum()),exact=int(g.exact.sum()),truth_best=int(g.truth_in_best.sum()),
                     omitted_generated=g[g.original_rank.eq(0)&g.generated].name.tolist(),
                     omitted_supported=g[g.original_rank.eq(0)&g.truth_supported].name.tolist())
            report[panel].setdefault(tag,{})[arm]=m
        print(panel,report[panel]["ice"]["real"],flush=True)
    (HERE/"results.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    evaluate()
