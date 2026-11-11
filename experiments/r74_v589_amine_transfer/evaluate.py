"""Score a locked R74 pair using only the already evaluated R69 labels."""
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root/"tools"))
from metric_key import metric_key
from functools import lru_cache
key=lru_cache(None)(metric_key)
w=here/"run"
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lock=read(w/"experiment_lock.json")
assert lock["baseline"]==sha(w/"submission.csv") and lock["treatment"]==sha(w/"treatment.csv")
assert lock["protocol"]==sha(here/"PROTOCOL.txt") and lock["code"]==sha(here/"transfer.py")
p=root/"experiments/r69_fresh_mass_confirmation"
assert read(p/"evaluation_v1/EVALUATION_FREEZE.json")["status"]=="COMPLETE_SINGLE_PREINSCRIBED_EVALUATION"
labels={x["case_id"]:x for x in read(p/"panel/curator_private/answers_DO_NOT_OPEN_BEFORE_FREEZE.json")["cases"]}
tables=[]
for filename in ["submission.csv","treatment.csv"]:
    tab=pd.read_csv(w/filename,dtype=str,keep_default_na=False)
    table={mid:[key(s) for s in joined.split(";")] for mid,joined in tab.itertuples(index=False)}
    assert set(table)==set(labels) and len(tab)==40
    assert all(None not in keys and 1<=len(keys)<=25 and len(keys)==len(set(keys)) for keys in table.values())
    tables.append(table)
rr=[]
for mid,a in labels.items():
    ranks=[v[mid].index(a["key"])+1 if a["key"] in v[mid] else 0 for v in tables]
    assert tables[0][mid][:2]==tables[1][mid][:2]
    rr.append(dict(query=mid,group="withdrawn" if a["structure_withdrawn"] else "intact",decision=lock["reasons"][mid],
                   changed=tables[0][mid]!=tables[1][mid],base_rank=ranks[0],new_rank=ranks[1]))
summary={}
for group in ["all","withdrawn","intact"]:
    rows=[r for r in rr if group=="all" or r["group"]==group]
    info={"n":len(rows)}
    for arm in ("base","new"):
        ranks=[r[arm+"_rank"] for r in rows]
        info[arm]=dict(mrr=float(np.mean([1/i if i else 0 for i in ranks])),
                       top1=sum(i==1 for i in ranks),top3=sum(0<i<=3 for i in ranks),top25=sum(i>0 for i in ranks))
    delta=[(1/r["new_rank"] if r["new_rank"] else 0)-(1/r["base_rank"] if r["base_rank"] else 0) for r in rows]
    info.update(changed=sum(r["changed"] for r in rows),gains=sum(d>0 for d in delta),losses=sum(d<0 for d in delta),delta_mrr=float(np.mean(delta)))
    summary[group]=info
with (w/"case_results.csv").open("x",encoding="utf-8",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rr[0].keys());writer.writeheader();writer.writerows(rr)
with (w/"results.json").open("x",encoding="utf8") as f:json.dump(summary,f,indent=2)
print(json.dumps(summary))
