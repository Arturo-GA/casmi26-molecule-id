"""Join historical outcomes only after a panel's actions have been sealed."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd

from public_scorer import EXP, HERE, R74, R80, RESULTS, WORK, development, read, save, sha

POLICIES = ("original","r85","r86","two_next","contrast","guard")
COMPARISONS = (("original","r85"),("r85","r86"),("r86","two_next"),("r86","contrast"),
               ("r86","guard"),("contrast","guard"),("original","guard"))


def truth_for(panel, ids):
    if panel == "r74":
        path = EXP/"r69_fresh_mass_confirmation/panel/curator_private/answers_DO_NOT_OPEN_BEFORE_FREEZE.json"
        source = read(path)["cases"]
        labels = pd.DataFrame([dict(query=r["case_id"],key=r["key"],scaffold=r["scaffold_group"],source="enveda-np-examples",
                                    withdrawn=r["structure_withdrawn"]) for r in source]).set_index("query")
        prior = pd.read_csv(R74/"run/case_results.csv").set_index("query").base_rank.to_dict()
    elif panel == "r78":
        path = EXP/"r79_v589_candidate_audit/casos_r78.csv"
        raw = pd.read_csv(path)
        labels = raw.rename(columns=dict(consulta="query",identidad="key",esqueleto="scaffold",retirada="withdrawn")).set_index("query")
        labels["source"] = labels.grupo.map({"NP":"enveda-np-examples","transfer":"enveda-180"})
        assert labels.source.notna().all(), labels.grupo.value_counts().to_dict()
        archived = read(EXP/"r78_v589_fresh_confirmation/RESULTS.json")["per"]
        prior = {row["query"]:row["base_rank"] for row in archived}
    else:
        path = R80/"evaluation_only.csv"
        assert ids == development() and sha(path) == read(EXP/"r80_v589_polarity/panel.json")["truth"]
        # Read the outcome only for identifiers already disclosed in the development table.
        with path.open(newline="", encoding="utf-8-sig") as stream:
            selected = [r for r in csv.DictReader(stream) if r["query"] in ids]
        labels = pd.DataFrame(selected).set_index("query")
        labels["withdrawn"] = False
        prior = {}
    assert labels.index.is_unique and set(labels.index) == ids
    return labels, prior, sha(path)


def pos(seq, key):
    return seq.index(key)+1 if key in seq else 0


def rr(v):
    return np.divide(1.,v, out=np.zeros(len(v)), where=v>0)


def cluster_ci(delta, scaffolds):
    _, group = np.unique(scaffolds, return_inverse=True)
    counts = np.bincount(group)
    sums = np.bincount(group, weights=delta)
    rng = np.random.default_rng(90091)
    means = []
    for _ in range(20):
        indices = rng.integers(len(counts), size=(250,len(counts)))
        means.extend(sums[indices].sum(axis=1)/counts[indices].sum(axis=1))
    return np.quantile(means,[.025,.975]).tolist()


def compare(frame, base, active):
    a,b = frame[base].to_numpy(),frame[active].to_numpy()
    changed = frame[f"{base}_{active}_changed"].to_numpy()
    delta = rr(b)-rr(a)
    risk = int(((a>0)&changed).sum())
    lost = int(((a>0)&(b==0)).sum())
    return dict(changed=int(changed.sum()), existing_correct_on_changed=risk, added=int(((a==0)&(b>0)).sum()),
                lost=lost, worse_kept=int(((b>a)&(a>0)).sum()), better_kept=int(((b<a)&(b>0)).sum()),
                positive=int((delta>0).sum()), negative=int((delta<0).sum()), mrr_delta=float(delta.mean()),
                ci95_scaffold=cluster_ci(delta, frame.scaffold),
                upper95_loss_if_zero=(float(1-.05**(1/risk)) if risk and lost==0 else None))


def summarize(frame):
    measures = {arm:dict(top1=int(frame[arm].eq(1).sum()), top10=int(frame[arm].between(1,10).sum()),
                         top25=int(frame[arm].gt(0).sum()),mrr=float(rr(frame[arm].to_numpy()).mean())) for arm in POLICIES}
    pairs = {f"{a}_{b}":compare(frame,a,b) for a,b in COMPARISONS}
    return dict(n=len(frame), identities=int(frame.key.nunique()), scaffolds=int(frame.scaffold.nunique()),
                in_pool=int(frame.pool_rank.gt(0).sum()), missing_base=int(frame.original.eq(0).sum()),
                missing_base_in_pool=int((frame.original.eq(0)&frame.pool_rank.gt(0)).sum()),
                missing_r86_in_late_pool=int((frame.r86.eq(0)&frame.pool_rank.gt(25)).sum()),
                ranks=measures, comparisons=pairs)


def score(panel):
    lock = read(RESULTS/f"{panel}_lock.json")
    blind = WORK/f"{panel}_blind.json"
    assert sha(blind)==lock["decisions"] and sha(HERE/"PROTOCOL.txt")==lock["protocol"]
    arms = read(blind)
    labels, prior, truth_sha = truth_for(panel,set(arms))
    records = []
    for q,row in sorted(arms.items()):
        t = labels.loc[q]
        rec = dict(query=q,key=t.key,source=t.source,scaffold=int(t.scaffold),withdrawn=bool(t.withdrawn),
                   pool_rank=pos(row["pool"],t.key),pool_size=len(row["pool"]),start_size=len(row["original"]))
        for arm in POLICIES:
            rec[arm] = pos(row[arm],t.key)
        if prior:
            assert rec["original"] == prior[q], (q,rec["original"],prior[q])
        for a,b in COMPARISONS:
            rec[f"{a}_{b}_changed"] = row[a]!=row[b]
        rec["guard_added_keys"] = "|".join(k for k in row["guard"] if k and k not in row["r86"])
        rec["guard_removed_keys"] = "|".join(k for k in row["r86"] if k and k not in row["guard"])
        records.append(rec)
    frame = pd.DataFrame(records)
    out = RESULTS/f"{panel}_por_consulta.csv"
    frame.to_csv(out,index=False,lineterminator="\n")
    strata = {source:summarize(group) for source,group in frame.groupby("source")}
    if panel!="dev":
        strata.update({"retirada" if flag else "intacta":summarize(group) for flag,group in frame.groupby("withdrawn")})
    summary = dict(panel=panel, actions=lock["decisions"],truth=truth_sha,per_query=sha(out),
                   historical_ranks_reproduced=len(prior), overall=summarize(frame), strata=strata)
    if panel=="dev":
        pop = np.where(frame.pool_rank.between(1,25),frame.pool_rank,0)
        summary["popularity"] = dict(top25=int((pop>0).sum()),top1=int((pop==1).sum()),mrr=float(rr(pop).mean()))
    save(RESULTS/f"{panel}_metrics.json",summary)
    if "CASMI_RUN_DIR" in os.environ:
        save(Path(os.environ["CASMI_RUN_DIR"])/"metrics.json",summary["overall"]["comparisons"]["original_guard"])
    print(panel, summary["overall"]["ranks"], summary["overall"]["comparisons"]["original_guard"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel",choices=["r74","r78","dev"])
    score(parser.parse_args().panel)
