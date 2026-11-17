"""Independent audit of frozen ranking scores; no learner/source-runner import."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import collections
import hashlib
import itertools
import json
import math
from pathlib import Path
import time
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "msn_oracle_20261116"
ARMS = ("A", "Cbag", "Cedge", "Cperm0", "Cperm1", "Cperm2")
COMPARATORS = ("A", "Cbag", "Cperm0", "Cperm1", "Cperm2", "uniform")
ENDPOINTS = ("top1_expected", "mrr_expected")
TOL = 1e-12

def read(rel):
    return json.loads((SOURCE / rel).read_text(encoding="utf-8"))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=0, abs_tol=TOL), (a, b)

def metric(values, gold, keys):
    assert len(values) == len(keys) and all(math.isfinite(x) for x in values)
    ref = values[gold]
    above = sum(x > ref + TOL for x in values)
    tied = sum(abs(x-ref) <= TOL for x in values)
    ranks = list(range(above+1, above+tied+1))
    leaders = [k for k, v in zip(keys, values) if abs(v-max(values)) <= TOL]
    selected = min(leaders, key=lambda k: hashlib.sha256(("E09-tie|"+k).encode()).digest())
    return dict(top1_expected=1/tied if above == 0 else 0.,
                mrr_expected=math.fsum(1/r for r in ranks)/tied,
                top1_strict=int(above == 0 and tied == 1),
                top1_deterministic=int(selected == keys[gold]),
                true_tie_size=tied, strictly_better=above)

def uniform(k):
    return {"top1_expected":1/k, "mrr_expected":math.fsum(1/r for r in range(1,k+1))/k}

def toy_checks():
    tests = []
    for nbetter, ntied in ((0,2), (1,2), (1,3), (0,4)):
        values = [2.]*nbetter + [1.]*ntied + [0.]
        keys = list(map(str, range(len(values))))
        m = metric(values, nbetter, keys)
        occupied = []
        for permutation in itertools.permutations(range(ntied)):
            occupied.append(nbetter+permutation.index(0)+1)
        close(m["mrr_expected"], math.fsum(1/r for r in occupied)/len(occupied))
        close(m["top1_expected"], sum(r == 1 for r in occupied)/len(occupied))
        assert abs(m["mrr_expected"]-1/(sum(occupied)/len(occupied))) > 0.001
        assert m["top1_strict"] == 0
        tests.append({"better":nbetter,"tied":ntied,"expected_mrr":m["mrr_expected"],
                      "reciprocal_mean_rank_rejected":1/(sum(occupied)/len(occupied))})
    close(metric([2.,1.],0,["g","r"])["top1_strict"],1)
    close(uniform(4)["mrr_expected"],25/48)
    close((uniform(2)["top1_expected"]+uniform(4)["top1_expected"])/2,3/8)
    assert abs(3/8-1/3) > 0.01
    # Group A has two identities, B one. A/B sample must average 3 rows.
    vals = [1.,1.,0.]
    group_rows = [[0,1],[2]]
    draw = [idx for group in (0,1) for idx in group_rows[group]]
    close(math.fsum(vals[i] for i in draw)/len(draw),2/3)
    assert 2/3 != 1/2
    return {"enumerated_tie_cases":tests,"heterogeneous_K_and_group_sizes":"PASS"}

def describe(rows):
    components = sorted({r["component_id"] for r in rows})
    members = [[i for i,r in enumerate(rows) if r["component_id"] == g] for g in components]
    rng = np.random.default_rng(20261117)
    draws = rng.integers(0,len(components),size=(1000,len(components)))
    # Expand whole groups directly; do not reuse the runner's weighted-sum implementation.
    expanded = [np.array([i for c in selected for i in members[c]],dtype=np.int64) for selected in draws]
    vectors = {a:{m:np.array([r["metrics"][a][m] for r in rows])
                  for m in (ENDPOINTS if a == "uniform" else (*ENDPOINTS,"top1_strict","top1_deterministic"))}
               for a in (*ARMS,"uniform")}
    out = {"identities":len(rows),"components":len(components),
           "candidate_count_histogram":dict(collections.Counter(str(len(r["candidates"])) for r in rows)),
           "metrics":{a:{m:float(v.mean()) for m,v in mm.items()} for a,mm in vectors.items()},"comparisons":{}}
    for other in COMPARATORS:
        cmp = {}
        for endpoint in ENDPOINTS:
            delta = vectors["Cedge"][endpoint]-vectors[other][endpoint]
            bootstrap = np.array([float(delta[idx].mean()) for idx in expanded])
            cmp[endpoint] = dict(delta_mean=float(delta.mean()),
                positive_identities=int(sum(delta>TOL)),negative_identities=int(sum(delta<-TOL)),
                ties=int(sum(abs(delta)<=TOL)),positive_sum=float(sum(x for x in delta if x>0)),
                negative_sum=float(sum(x for x in delta if x<0)),
                component_bootstrap_95_descriptive=np.quantile(bootstrap,[.025,.975],method="linear").tolist())
        if other != "uniform":
            a,b=vectors["Cedge"]["top1_strict"],vectors[other]["top1_strict"]
            cmp["strict_top1_gains"]=int(sum((a==1)&(b==0)))
            cmp["strict_top1_losses"]=int(sum((a==0)&(b==1)))
        out["comparisons"][other]=cmp
    return out

def recursively_equal(a,b,path=""):
    if isinstance(a,dict):
        assert set(a)==set(b),(path,set(a),set(b))
        for k in a:recursively_equal(a[k],b[k],path+"/"+k)
    elif isinstance(a,list):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):recursively_equal(x,y,path+"/"+str(i))
    elif isinstance(a,(int,float)) and not isinstance(a,bool):
        close(a,b)
    else:assert a==b,(path,a,b)

def main():
    start=time.process_time()
    toys=toy_checks()
    summary=read("SUMMARY.json");freeze=read("FREEZE.json");part=read("PARTITION.json")
    identity_records=read("data/identities.json");records={r["metric_key"]:r for r in identity_records}
    effects={r["metric_key"]:r for r in read("data/feature_effectiveness.json")}
    rows=read("data/all_scores.json");saved=read("data/metrics.json")
    pins={"PROTOCOL.txt":freeze["protocol_sha256"],"run.py":freeze["code_sha256"],
          "PARTITION.json":freeze["partition_sha256"],"data/identities.json":freeze["identities_sha256"],
          "data/all_scores.json":summary["all_scores_sha256"],"data/metrics.json":summary["metrics_sha256"],
          "FREEZE.json":summary["freeze_sha256"],"FEATURE_AUDIT.json":summary["feature_audit_sha256"]}
    for rel,want in pins.items():assert sha(SOURCE/rel)==want,rel
    assert len(rows)==part["partitions"]["heldout"]["ranking_eligible"]==59
    assert len({r["metric_key"] for r in rows})==len(rows)
    train_components={r["component_id"] for r in identity_records if r["split"]=="train"}
    expected_ids={r["metric_key"] for r in identity_records if r["split"]=="heldout" and r["ranking_eligible"]}
    assert {r["metric_key"] for r in rows}==expected_ids
    assert len(rows)==len(saved)
    train_alternatives=0;queries_with_train=0;ties=collections.Counter();seed_counts=[0,0,0]
    for row,other in zip(rows,saved):
        recursively_equal(row,{k:v for k,v in other.items() if k!="metrics"})
        rec=records[row["metric_key"]]
        assert rec["split"]=="heldout" and rec["connected"] and rec["unambiguous"]
        assert row["component_id"]==rec["component_id"] and row["component_id"] not in train_components
        candidates=row["candidates"]
        assert candidates==rec["candidates"] and len(candidates)==len(set(candidates)) and len(candidates)>=2
        assert candidates.count(row["metric_key"])==1 and set(row["scores"])==set(ARMS)
        assert row["feature_effective"]==effects[row["metric_key"]]["effective"]
        assert len(row["feature_effective"])==3 and all(type(v) is bool for v in row["feature_effective"])
        seed_counts=[a+int(b) for a,b in zip(seed_counts,row["feature_effective"])]
        assert all(records[c]["formulas"]==rec["formulas"] for c in candidates)
        ntrain=sum(records[c]["split"]=="train" for c in candidates)
        train_alternatives+=ntrain;queries_with_train+=bool(ntrain)
        gold=candidates.index(row["metric_key"])
        row["metrics"]={a:metric(row["scores"][a],gold,candidates) for a in ARMS}
        recursively_equal(row["metrics"],other["metrics"])
        for a,m in row["metrics"].items():ties[a]+=int(m["true_tie_size"]>1)
        row["metrics"]["uniform"]=uniform(len(candidates))
    populations={"primary":describe(rows),"effective":describe([r for r in rows if any(r["feature_effective"])])}
    for name,pop in populations.items():recursively_equal(pop,summary[name],name)
    assert populations["primary"]["components"]==part["partitions"]["heldout"]["ranking_components"]==25
    sufficient=populations["effective"]["identities"]>=10 and populations["effective"]["components"]>=5
    dominance={name:all(c[m]["delta_mean"]>TOL for c in p["comparisons"].values() for m in ENDPOINTS) for name,p in populations.items()}
    math_dominance={name:all(c[m]["delta_mean"]>0 for c in p["comparisons"].values() for m in ENDPOINTS) for name,p in populations.items()}
    assert dominance==math_dominance==summary["gate"]["dominance"]
    assert sufficient==summary["gate"]["effective_population_sufficient"]
    passed=sufficient and all(dominance.values())
    assert passed==summary["student_design_gate_passed"]
    assert summary["status"]==("PASS_DESCRIPTIVE" if passed else "NO_PASS")
    report={"status":"PASS_AUDIT","experiment_status":summary["status"],"model_retrained":False,
        "checks":{"source_pins":True,"per_identity_metrics":True,"aggregate_metrics":True,
                  "paired_component_bootstrap_explicit_row_expansion":True,"gate":True,
                  "query_components_disjoint_from_fit":True},"source_sha256":pins,
        "toy_checks":toys,"populations":populations,"feature_effective_primary_per_seed":seed_counts,
        "gold_tie_size_above_one_by_arm":dict(ties),
        "candidate_split":{"queries_with_train_alternatives":queries_with_train,
                           "train_alternative_slots":train_alternatives,
                           "total_candidate_slots":sum(len(r["candidates"]) for r in rows)},
        "audit_code_sha256":sha(Path(__file__)),"audit_protocol_sha256":sha(HERE/"PROTOCOL.txt"),
        "resources":{"cpu_seconds":time.process_time()-start,"cpu_cores":1,"gpu_hours":0,"cloud_usd":0},
        "limits":["Post-run audit of original frozen criteria, not a new preregistration",
                  "No independent re-creation of spectral features, fitted kernels or partition closure",
                  "True formula and heldout MSn privileged; rivals can belong to train",
                  "59 identities and 25 components; views, null seeds and bootstrap draws not extra molecules",
                  "Bootstrap descriptive only; no inference about all chemical information or external generalization"]}
    (HERE/"AUDIT.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"status":report["status"],"experiment_status":report["experiment_status"],
                      "candidate_split":report["candidate_split"],"cpu_seconds":report["resources"]["cpu_seconds"]}))

if __name__=="__main__":main()
