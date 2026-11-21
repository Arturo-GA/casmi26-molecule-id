"""Paired comparison of the already available same-slot R85 option."""
import argparse
import os
from pathlib import Path

import pandas as pd

from public_scorer import HERE, RESULTS, WORK, read, save, sha
from score_locked import compare, pos, rr


def summarize(frame):
    return dict(n=len(frame),ranks={k:dict(mrr=float(rr(frame[k].to_numpy()).mean()),
                top1=int(frame[k].eq(1).sum()),top25=int(frame[k].gt(0).sum())) for k in ("original","adaptive","same")},
                original_vs_same=compare(frame,"original","same"),adaptive_vs_same=compare(frame,"adaptive","same"))


def score(panel):
    lock = read(RESULTS/f"{panel}_same_lock.json")
    blind = WORK/f"{panel}_same_blind.json"
    assert sha(blind)==lock["decisions"] and lock["protocol"]==sha(HERE/"R92_PUESTO.txt")
    fixed = read(blind)
    if panel=="reserve":
        from public_scorer import R80, EXP
        prior = read(WORK/"reserve_adaptive.json")
        assert sha(WORK/"reserve_adaptive.json")==lock["parent"]
        assert sha(R80/"evaluation_only.csv")==read(EXP/"r80_v589_polarity/panel.json")["truth"]
        all_labels = pd.read_csv(R80/"evaluation_only.csv").set_index("query")
        table = all_labels.loc[sorted(prior)]
        assert len(table)==199
    else:
        parent = WORK/f"{panel}_blind.json"
        assert sha(parent) == lock["parent"]
        prior = read(parent)
        path = RESULTS/f"{panel}_por_consulta.csv"
        assert sha(path)==read(RESULTS/f"{panel}_metrics.json")["per_query"]
        table = pd.read_csv(path).set_index("query")
    assert set(table.index)==set(prior)==set(fixed)
    records = []
    for q,row in table.iterrows():
        original,adaptive,same = prior[q]["original"],prior[q]["guard"],fixed[q]["guard"]
        assert original==fixed[q]["original"]
        before = pos(original,row.key)
        retained = pos(same,row.key)
        if before and retained:
            assert before == retained, (q,before,retained)
        records.append(dict(query=q,key=row.key,scaffold=int(row.scaffold),source=row.source,original=before,
                            adaptive=pos(adaptive,row.key),same=retained,
                            original_same_changed=original!=same,adaptive_same_changed=adaptive!=same))
    result = pd.DataFrame(records)
    file = RESULTS/f"{panel}_same_por_consulta.csv"
    result.to_csv(file,index=False,lineterminator="\n")
    summary = dict(panel=panel,lock=sha(RESULTS/f"{panel}_same_lock.json"),per_query=sha(file),
                   overall=summarize(result),by_source={s:summarize(g) for s,g in result.groupby("source")})
    save(RESULTS/f"{panel}_same_metrics.json",summary)
    if "CASMI_RUN_DIR" in os.environ:
        save(Path(os.environ["CASMI_RUN_DIR"])/"metrics.json",summary["overall"]["original_vs_same"])
    print(panel,summary["overall"]["ranks"],summary["overall"]["original_vs_same"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel",choices=["r74","r78","dev","reserve"])
    score(parser.parse_args().panel)
