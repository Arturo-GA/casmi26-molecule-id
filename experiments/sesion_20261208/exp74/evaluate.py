"""Score frozen lists and isolate the signal that depends on the FR checkpoint."""

from collections import defaultdict
from pathlib import Path
import json
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"exp61"))
import prepare as first


def rank(order, truth):
    return 1+order.index(truth) if truth in order else 0


def rr(r):
    return 1/r if r else 0


def summary(rows):
    arms = {}
    count=len(rows)
    for name in rows[0]["arms"]:
        compare=[(r["base"],r["arms"][name]) for r in rows]
        arms[name]=dict(rescued=sum(a==0 and b>0 for a,b in compare), lost=sum(a>0 and b==0 for a,b in compare),
                        first_gain=sum(a!=1 and b==1 for a,b in compare), first_loss=sum(a==1 and b!=1 for a,b in compare),
                        delta_mrr=mean(rr(b)-rr(a) for a,b in compare), changed=sum(name in r["changed"] for r in rows))
    return dict(n=count,missed=sum(r["base"]==0 for r in rows), extra_ceiling=sum(r["truth_extra"] for r in rows),
                donor_covered=sum(r["donor_views"]>0 for r in rows),arms=arms)


def main():
    freeze=first.read(HERE/"freeze.json")
    by_panel=defaultdict(list)
    for panel,digest in freeze.items():
        path=HERE/(panel+"_blind.json")
        assert first.sha(path)==digest
        sealed=first.read(path)
        assert sealed["hashes"]["protocol"]==first.sha(HERE/"PROTOCOL.md")
        for label in first.read(ROOT/first.PANELS[panel]/"labels.json"):
            mid=label["molecule_id"]
            r=sealed["rows"][mid]
            base=r["base"]
            truth=label["truth_metric_key"]
            row=dict(mid=mid,name=label["name"],base=rank(base,truth),truth_extra=truth in r["extras"],
                     donor_views=r["donor_views"],arms={},changed=[])
            for origin,data in r["arms"].items():
                for model,decision in data["choices"].items():
                    if model.startswith("blend"):
                        lists={model:decision}
                    else:
                        head,tail=decision["head"],decision["tail"]
                        lists={model+"_head":([head]+[s for s in base if s!=head]) if head else base,
                               model+"_tail":base[:24]+[tail] if tail else base}
                    for arm,order in lists.items():
                        assert len(set(order))==len(order)<=25 and all(order)
                        name=origin+"_"+arm
                        row["arms"][name]=rank(order,truth)
                        if base!=order:
                            row["changed"].append(name)
            by_panel[panel].append(row)
    flat=sum(by_panel.values(),[])
    assert len(flat)==len({r["mid"] for r in flat})==294
    stats={p:summary(rows) for p,rows in dict(by_panel,all=flat).items()}
    (HERE/"results.json").write_text(json.dumps(dict(summary=stats,rows=by_panel,seal=first.sha(HERE/"freeze.json")),
                                              indent=2),encoding="utf8")
    print(stats["all"],flush=True)


if __name__=="__main__":
    main()
