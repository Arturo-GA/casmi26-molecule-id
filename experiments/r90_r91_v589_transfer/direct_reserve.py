"""Independent R93 replay directly from V589, bypassing the unrelated R85 admission inputs."""
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

from public_scorer import BANK, EXP, HERE, RESULTS, ROOT, R80, WORK, development, read, save, sha
from verify_reserve import first, original_lists

sys.path.append(str(ROOT))
from experiments.r90_r91_v589_transfer import run as trial
from catalog_entry import decide
from score_locked import compare, rr


def run():
    source=read(RESULTS/"r93_confirmacion_lock.json")
    assert all(sha(HERE/name)==value for name,value in source.items())
    priority=read(RESULTS/"prior_confirmacion_lock.json")
    assert all(sha(HERE/name)==value for name,value in priority.items())
    keys,structures,lock=original_lists()
    ids=sorted(set(keys)-development())
    assert len(ids)==199
    pins=trial.pins()
    assert pins["r86_bank"]==sha(BANK)
    bank=read(BANK)
    neural=[]
    for arm in ("contrast","peaks"):
        f=trial.PREV_WORK/f"{arm}_reserve.json"
        assert pins["reserved_scores"][arm]==sha(f)
        neural.append(read(f))
    pools={}
    missing={}
    smiles={}
    for q in ids:
        smiles[q]=[s.strip() for s in structures[q].split(";") if s.strip()]
        p=bank[q]["pool"]
        assert all(v[q] is None or len(v[q])==len(p) for v in neural)
        pools[q]=[(s,k,r+[None if v[q] is None else v[q][i] for v in neural]) for i,(s,k,r) in enumerate(p)]
        known={s for s,k,_ in pools[q]}
        missing[q]=[s for s in smiles[q] if s not in known]
    scans=trial.queries(R80/"queries.parquet")
    print("R93 directo",len(ids),"consultas",sum(map(len,missing.values())),"lecturas adicionales",flush=True)
    extra=trial.extra_readouts({q:scans[q] for q in ids},missing)
    rules=trial.thresholds()
    predicted={}
    for q in ids:
        old=keys[q]
        a=decide(pools[q],smiles[q],old,extra[q],rules["contrast"])
        proposal=None
        if a:
            first_missing=next(k for s,k,r in pools[q][:25] if k not in old)
            proposal=[a[0],first_missing]
        predicted[q]=dict(original=old,action=a,prior=trial.replace(old,proposal),spectral=trial.replace(old,a))
    dest=WORK/"reserve_direct_blind.json"
    save(dest,predicted)
    save(RESULTS/"reserve_direct_lock.json",dict(predictions=sha(dest),queries=len(ids),base=lock["prediction_sha"],
        program=sha(HERE/"direct_reserve.py"),spectral_rules=source,priority_rules=priority,device=trial.torch.cuda.get_device_name()))
    labels=R80/"evaluation_only.csv"
    assert sha(labels)==read(EXP/"r80_v589_polarity/panel.json")["truth"]
    truth=pd.read_csv(labels).set_index("query")
    rows=[]
    for q,p in predicted.items():
        t=truth.loc[q]
        rows.append(dict(query=q,scaffold=int(t.scaffold),source=t.source,original=first(p["original"],t.key),
                         prior=first(p["prior"],t.key),spectral=first(p["spectral"],t.key),
                         original_prior_changed=p["prior"]!=p["original"],original_spectral_changed=p["spectral"]!=p["original"]))
    frame=pd.DataFrame(rows)
    def summarize(f):
        return dict(n=len(f),mrr={a:float(rr(f[a]).mean()) for a in ("original","spectral","prior")},
                    primary=compare(f,"original","prior"),spectral=compare(f,"original","spectral"))
    r=dict(overall=summarize(frame),sources={s:summarize(g) for s,g in frame.groupby("source")},
           blind=sha(dest))
    save(RESULTS/"reserve_direct_metrics.json",r)
    print(r["overall"],flush=True)


if __name__=="__main__":
    trial.torch.set_num_threads(2)
    trial.torch.set_float32_matmul_precision("highest")
    with threadpool_limits(limits=2):
        run()
