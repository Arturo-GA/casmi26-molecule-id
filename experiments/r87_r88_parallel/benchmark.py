"""Select the policies on calibration, seal every prediction and score the independent panel."""
from datetime import datetime, timezone
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from inputs import CACHE85, HERE, R85, RESULTS, WORK, read, save, sha
from compare import ci, rank, reciprocal
from run import THRESHOLDS, admitted, materialize, paired_ci, target_index

ARMS = ("union","two_next","contrast","peaks")


def priority(trial):
    return trial["expelled"]==0, trial["added"], trial["delta_mrr"], -trial["changes"]


def pick(case_map, truth, arm):
    base = np.array([rank(r["base"],target_index(r,truth[q])) for q,r in case_map.items()])
    thresholds = ("all","off") if arm=="union" else THRESHOLDS
    trials = []
    for th in thresholds:
        acts = [admitted(r[arm],th) for r in case_map.values()]
        predicted = np.array([rank(materialize(r,a),target_index(r,truth[q])) for (q,r),a in zip(case_map.items(),acts)])
        trials.append(dict(threshold=th,changes=sum(a is not None for a in acts),added=int(((base==0)&(predicted>0)).sum()),
                      expelled=int(((base>0)&(predicted==0)).sum()),delta_mrr=float((reciprocal(predicted)-reciprocal(base)).mean())))
    eligible = [z for z in trials if not z["expelled"]]
    return dict(chosen=max(eligible,key=priority),grid=trials)


def summarize(rows, name):
    before = rows.r86.to_numpy()
    after = rows[name].to_numpy()
    changes = rows["change_"+name].to_numpy()
    diff = reciprocal(after)-reciprocal(before)
    at_risk = int(((before>0)&changes).sum())
    dropped = int(((before>0)&(after==0)).sum())
    return dict(changes=int(changes.sum()),at_risk=at_risk,added=int(((before==0)&(after>0)).sum()),
                expelled=dropped,demoted=int(((before>0)&(after>before)).sum()),top25=int((after>0).sum()),
                mrr=float(reciprocal(after).mean()),delta_mrr=float(diff.mean()),ci95=paired_ci(diff,rows.scaffold),
                eviction_upper95=float(beta.ppf(.95,dropped+1,at_risk-dropped)) if at_risk>dropped else (1. if at_risk else None))


def head_to_head(rows, arm, control):
    a,b = rows[arm].to_numpy(),rows[control].to_numpy()
    delta = reciprocal(a)-reciprocal(b)
    return dict(delta_mrr=float(delta.mean()),ci97_5=ci(delta,rows.scaffold),
                only_arm=int(((a>0)&(b==0)).sum()),only_control=int(((a==0)&(b>0)).sum()))


def evaluate():
    bank = read(RESULTS/"bank_lock.json")
    assert bank["bank"]==sha(WORK/"benchmark.json") and bank["generator"]==sha(HERE/"bank.py")
    all_cases = read(WORK/"benchmark.json")
    cases = {q:r for q,r in all_cases.items() if r["cohort"]!="reserve"}
    for arm in ARMS[2:]:
        lock = read(RESULTS/(arm+"_scores.json"))
        assert lock["model"]==sha(WORK/(arm+".pt")) and lock["bank"]==sha(RESULTS/"bank_lock.json")
        assert lock["proposals"]==sha(WORK/(arm+"_proposals.json")) and lock["scorer"]==sha(HERE/"score_model.py")
        packet = read(WORK/(arm+"_proposals.json"))
        assert set(packet)==set(cases)
        for q,r in packet.items():
            cases[q][arm] = r["proposal"]
            cases[q][arm+"_swapped"] = r["swapped"]
    cal_cases = {q:r for q,r in cases.items() if r["cohort"]=="cal"}
    hold = {q:r for q,r in cases.items() if r["cohort"]=="hold"}
    ref = read(R85/"references.json")
    assert sha(CACHE85/"reference_truth.csv")==ref["reference_truth"]
    reference = pd.read_csv(CACHE85/"reference_truth.csv")
    cal = reference.loc[reference.split.eq("cal")].set_index("query").key
    assert set(cal_cases)==set(cal.index) and len(cal)==695
    models = {arm:pick(cal_cases,cal,arm) for arm in ARMS}
    def winner(names):
        return max(names,key=lambda a:priority(models[a]["chosen"]))
    primary, network, control = winner(ARMS),winner(ARMS[2:]),winner(ARMS[:2])
    config = dict(policies=models,primary=primary,best_network=network,best_control=control,
                  selected_utc=datetime.now(timezone.utc).isoformat(),bank=sha(RESULTS/"bank_lock.json"),
                  scorer=sha(HERE/"benchmark.py"),protocol=sha(HERE/"PROTOCOL.txt"))
    save(RESULTS/"calibration.json",config)
    actions = {}
    for q,r in hold.items():
        a = {arm:admitted(r[arm],models[arm]["chosen"]["threshold"]) for arm in ARMS}
        candidate = r[network+"_swapped"]
        a["swapped"] = [a[network][0],candidate["new"]] if a[network] is not None and candidate is not None else None
        for act in a.values():
            materialize(r,act)
        actions[q] = a
    save(WORK/"hold_actions.json",actions)
    seal = dict(predictions=sha(WORK/"hold_actions.json"),calibration=sha(RESULTS/"calibration.json"),n=len(hold),
                program=sha(HERE/"benchmark.py"),model_scores={a:sha(RESULTS/(a+"_scores.json")) for a in ARMS[2:]},
                utc=datetime.now(timezone.utc).isoformat())
    save(RESULTS/"decisions_lock.json",seal)
    # Only now does the evaluator open the fresh reference identities.
    panel = read(RESULTS/"panel.json")
    assert panel["truth"]==sha(WORK/"hold_truth.csv") and panel["queries"]==bank["hold_queries"]
    labels = pd.read_csv(WORK/"hold_truth.csv")
    assert len(labels)==len(hold)==len(set(labels.scaffold)) and set(labels["query"])==set(hold)
    rows = []
    for t in labels.itertuples(index=False):
        r = hold[t.query]
        x = target_index(r,t.key)
        row = dict(query=t.query,scaffold=t.scaffold,key=t.key,in_pool=x>=0,conditions=r["conditions"],
                   r86=rank(r["base"],x),r85=rank(r["base85"],x))
        for arm,a in actions[t.query].items():
            after = materialize(r,a)
            row[arm] = rank(after,x)
            row["change_"+arm] = a is not None
            row["added_"+arm] = r["keys"][a[1]] if a is not None else ""
            row["removed_"+arm] = r["keys"][r["base"][a[0]]] if a is not None else ""
            row["slot_"+arm] = a[0]+1 if a is not None else 0
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS/"por_molecula.csv",index=False,lineterminator="\n")
    results = {arm:summarize(frame,arm) for arm in (*ARMS,"swapped")}
    comparisons = {arm:head_to_head(frame,arm,control) for arm in ARMS[2:]}
    chosen = results[primary]
    assert all(z["demoted"]==0 for z in results.values())
    passes = chosen["added"]>=3 and chosen["expelled"]==chosen["demoted"]==0 and chosen["ci95"][0]>0
    result = dict(n=len(frame),scaffolds=frame.scaffold.nunique(),in_pool=int(frame.in_pool.sum()),r85_top25=int(frame.r85.gt(0).sum()),
                  r86_top25=int(frame.r86.gt(0).sum()),r86_mrr=float(reciprocal(frame.r86).mean()),results=results,primary=primary,
                  best_control=control,best_network=network,neural_vs_control=comparisons,network_vs_swapped=head_to_head(frame,network,"swapped"),
                  passes=bool(passes),selected_net_beats_control=bool(comparisons[network]["ci97_5"][0]>0),
                  decisions=sha(RESULTS/"decisions_lock.json"),per_query=sha(RESULTS/"por_molecula.csv"))
    save(RESULTS/"metrics.json",result)
    if "CASMI_RUN_DIR" in os.environ:
        save(Path(os.environ["CASMI_RUN_DIR"])/"metrics.json",result)
    print("Política primaria",primary,"R86",result["r86_top25"],"resultados",[(k,z["added"],z["expelled"],round(z["mrr"],5)) for k,z in results.items()],flush=True)


if __name__=="__main__":
    evaluate()
