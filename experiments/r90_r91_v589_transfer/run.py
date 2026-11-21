"""Freeze the decisions for a genuine archived V589 panel or the two-network catalogue."""
import argparse
import os
import sys
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from public_scorer import BANK, EXP, HERE, RESULTS, ROOT, R86, WORK, development, read, save, sha
from archived import R78, allowed_catalogue, archive_inputs

sys.path.insert(0, str(EXP/"r89_consensus_guard"))
from config import CACHE85, PREV_RESULTS, PREV_WORK, R85
from experiments.r89_consensus_guard.transfer import assignment, extra_readouts, pins, thresholds
from experiments.r85_selective_replacement import predict
from compare import identity
from confirmation import arm_scores, replace, transfer_action, views
from shortlists import queries


def deployed_r85(scans, base, pools):
    frozen = read(R85/"model_lock.json")
    decisions = read(R85/"decision_freeze.json")
    assert sha(CACHE85/"confidence.joblib") == frozen["model"]
    assert all(sha(R85/name) == decisions["files"][name] for name in
               ("policy.py","measurements.py","experiment.py","shortlists.py"))
    # Supply the pinned, experiment-specific catalogue at the deployed predictor's retrieval boundary.
    # The original proposal and admission code runs as written, in an isolated process.
    with patch.object(predict, "catalog_candidates", lambda masses: {q:pools[q] for q in masses}):
        cases = predict.proposals(scans, base)
    if any(case["eligible"] for case in cases.values()):
        probabilities = predict.predictions(joblib.load(CACHE85/"confidence.joblib"), predict.features_for(cases,scans))
    else:
        probabilities = {}
    after = {}
    for q, case in cases.items():
        action = predict.choose("full", case, probabilities.get(q), frozen["parameters"]["full"])
        after[q] = predict.apply_action(base[q], case["smiles"][-1], action)
    return after


def public_evidence():
    ids = development()
    bank = {q:v["pool"] for q,v in read(BANK).items() if q in ids}
    assert set(bank) == ids and read(RESULTS/"r91_inputs.json")["bank"] == sha(BANK)
    neural = {}
    for arm in ("contrast","peaks"):
        path = PREV_WORK/f"{arm}_reserve.json"
        assert sha(path) == read(PREV_RESULTS/f"{arm}_scores.json")["reserved"]
        neural[arm] = {q:v for q,v in read(path).items() if q in ids}
    pools = {}
    for q, entries in bank.items():
        scores = [neural[arm][q] for arm in neural]
        assert all(values is None or len(values) == len(entries) for values in scores)
        pools[q] = [(s,k,raw+[None if v is None else v[i] for v in scores]) for i,(s,k,raw) in enumerate(entries)]
    source = pd.read_parquet(WORK/"dev_pool.parquet").set_index(["molecule_id","baseline_rank"])
    blended = np.zeros(len(source))
    count = np.zeros(len(source), int)
    manifests = {}
    for arm in ("public","v80"):
        path = WORK/f"dev_{arm}.parquet"
        manifests[arm] = sha(path)
        assert read(RESULTS/f"r91_{arm}.json")["output"] == manifests[arm]
        scored = pd.read_parquet(path).set_index(["molecule_id","baseline_rank"])
        assert scored[["smiles","key"]].equals(source[["smiles","key"]])
        valid = scored.neural_ok.to_numpy()
        g = scored.neural_score.fillna(0).groupby(level=0)
        z = (scored.neural_score.fillna(0)-g.transform("mean")) / g.transform(lambda a:a.std(ddof=0)).clip(lower=1e-6)
        assert np.isfinite(z).all()
        blended += np.where(valid, z, 0)
        count += valid
    source["score"] = blended / np.maximum(count,1)
    source["networks"] = count
    base, coverage = {}, {}
    for q in ids:
        if q not in source.index.get_level_values(0):
            base[q], coverage[q] = [], 0
        else:
            section = source.xs(q, level=0).sort_index()
            assert section.networks.nunique() == 1
            coverage[q] = int(section.networks.iloc[0])
            base[q] = section.sort_values("score",ascending=False,kind="stable").smiles.iloc[:25].tolist()
    return queries(WORK/"dev_queries.parquet"), base, pools, coverage, manifests


def decisions(base, after85, pools, extra):
    inverse_threshold = read(R86/"results/calibration.json")["inverse"]["chosen"]["threshold"]
    cutoffs = thresholds()
    rows = {}
    for q, cur in after85.items():
        p = pools[q]
        known = {s:r for s,k,r in p}
        known.update(extra[q])
        by_key = {k:s for s,k,r in p}
        old = list(map(identity, base[q]))
        keys = list(map(identity, cur))
        blocked = set(old+keys)
        outsiders = [(k,r) for s,k,r in p[25:] if k not in blocked]
        act = None
        if keys and all(keys) and all(s in known for s in cur) and outsiders:
            signals = arm_scores([r[:2] for s,k,r in p], [known[s][:2] for s in cur]+[r[:2] for k,r in outsiders], "inverse")
            act = transfer_action(keys,set(old),[k for k,r in outsiders],signals,inverse_threshold)
        keys86 = replace(keys, act)
        cur86 = replace(cur, [act[0],by_key[act[1]]] if act else None)
        actions = assignment(p,base[q],cur86,keys86,blocked.union(keys86),extra[q],cutoffs)
        row = dict(original=old,r85=keys,r86=keys86,pool=[k for s,k,r in p])
        for name, action in actions.items():
            row[name] = replace(keys86, action)
            assert row[name][:10] == keys86[:10] if len(keys86)>=10 else row[name][:len(keys86)] == keys86
        assert all(len(v)<=25 for k,v in row.items() if k!="pool")
        rows[q] = row
    return rows


def run(panel):
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    device = torch.cuda.get_device_name()
    manifest = pins()
    assert manifest == read(EXP/"r89_consensus_guard/results/transfer_lock.json")["pins"]
    print(panel, device, "verificando entradas", flush=True)
    if panel == "dev":
        scans,base,pools,coverage,origins = public_evidence()
        masks = {}
        extra = {q:{} for q in scans}
        candidates = {q:[(s,k) for s,k,r in p] for q,p in pools.items()}
    else:
        query, ranking, mask_dir, base = archive_inputs(panel)
        scans = queries(query)
        origins = dict(queries=sha(query),baseline=sha(ranking),mask=sha(mask_dir/"reference_mask.json"))
        if panel=="r78":
            pairs = read(R78/"R78_KAGGLE_PREDICCIONES.json")["rows"]
            assert all(list(map(identity,v)) == pairs[q]["baseline"] for q,v in base.items())
        _, masses = views(scans)
        candidates,masks = allowed_catalogue(masses, mask_dir)
        coverage = {}
        union = {q:list(dict.fromkeys([s for s,k in c]+base[q])) for q,c in candidates.items()}
        print(panel, len(scans), "consultas", sum(map(len,union.values())), "lecturas espectrales", flush=True)
        raw = extra_readouts(scans,union)
        pools = {q:[(s,k,raw[q][s]) for s,k in c] for q,c in candidates.items()}
        extra = {q:{s:raw[q][s] for s in original if s in raw[q]} for q,original in base.items()}
    assert set(scans) == set(base) == set(pools)
    focus = {q:v for q,v in base.items() if v}
    print(panel, "aplicando la política fijada", len(focus), flush=True)
    after85 = deployed_r85({q:scans[q] for q in focus},focus,candidates)
    after85.update({q:[] for q in base if q not in focus})
    catalog_keys = {q:set(k for s,k,r in p) for q,p in pools.items()}
    rows = decisions(base, after85, pools, extra)
    for q,row in rows.items():
        for arm in ("r85","r86","contrast","two_next","guard"):
            assert set(row[arm])-set(row["original"]) <= catalog_keys[q]
    blind = WORK/f"{panel}_blind.json"
    save(blind,rows)
    receipt = dict(panel=panel, n=len(rows), spectra=sum(map(len,scans.values())),
                   candidates=sum(map(len,pools.values())), device=device, decisions=sha(blind),
                   protocol=sha(HERE/"PROTOCOL.txt"),program=sha(HERE/"run.py"),archive_code=sha(HERE/"archived.py"),
                   original_inputs=origins,previous=manifest,valid_public_networks=coverage,
                   rejected_catalog_rows=masks)
    save(RESULTS/f"{panel}_lock.json",receipt)
    if "CASMI_RUN_DIR" in os.environ:
        save(Path(os.environ["CASMI_RUN_DIR"])/"metrics.json", {k:receipt[k] for k in ("panel","n","spectra","candidates","device","decisions")})
    print(panel, "decisiones selladas", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel",choices=["r74","r78","dev"])
    with threadpool_limits(limits=2):
        run(parser.parse_args().panel)
