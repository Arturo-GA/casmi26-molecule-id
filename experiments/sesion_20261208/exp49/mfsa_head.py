"""Apply the post-hoc portable Exp49 rule to an independent publication on a local control."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from dreams_wide import rank25
from dreams_windows import EXP43, cell44, pool_setup, digest, read, save
from run import donor_pairs, embed
from features import HERE, ROOT, votes
from compare import key, apply, rank, summarize

BASE = ROOT / "exp29"
OUT = HERE / "mfsa"
QUERY = BASE / "blind/casmi_blind_panel.parquet"


def freeze():
    OUT.mkdir(exist_ok=True)
    cert = read(BASE / "exp19_full/freeze.json")
    check = {"base": BASE / "local_control/full1_pool_top25.csv", "query": QUERY,
             "isdb": BASE / "transfer/isdb.parquet", "fresh": BASE / "exp19_full/fresh.parquet",
             "heads": BASE / "exp19_full/heads.json", "tails": BASE / "exp19_full/tails.parquet"}
    refs = read(BASE / "local_control/full1_freeze.json")
    assert digest(check["base"]) == refs["artifacts"][check["base"].name]
    assert digest(QUERY) == cert["panel"] and digest(check["isdb"]) == cert["isdb"]
    assert all(digest(check[k]) == cert["artifacts"][check[k].name] for k in ("fresh", "heads", "tails"))
    scope, _ = cell44()
    embedding = OUT / "mfsa_embeddings.npz"
    if not embedding.exists():
        torch.set_num_threads(3)
        embed(scope, {"mfsa": {"query": QUERY}}, 8)
        (EXP43 / "mfsa_embeddings.npz").replace(embedding)
    pool_setup(scope)
    scans = pd.read_parquet(QUERY)
    with np.load(embedding, allow_pickle=False) as pack:
        assert pack["source_sha256"].item() == digest(QUERY)
        scans = scans.iloc[pack["input_rows"]]
        assert scans.spectrum_id.tolist() == pack["spectrum_ids"].tolist()
        z = scope["_bnorm"](pack["z"])
    idx, neutrals, mass = defaultdict(list), defaultdict(list), {}
    for i, row in enumerate(scans.itertuples(index=False)):
        idx[row.molecule_id].append(i)
        m = scope["_neutral"](float(row.precursor_mz), row.adduct)
        neutrals[row.molecule_id].append(m if m is not None else np.nan)
        if m is not None and np.isfinite(m):
            mass.setdefault(row.molecule_id, float(m))
    scope["_neutm"] = neutrals
    donors = donor_pairs(mass)
    grouped = {mid: scope["_bnorm"](z[rows].mean(0, keepdims=True))[0] for mid, rows in idx.items()}
    ranked = {"observed": [], "donor": []}
    canonical = lru_cache(None)(key)
    for mid in sorted(donors):
        rows = scope["_window"](mid)
        if not rows:
            continue
        vec = scope["_bnorm"](np.asarray(scope["_mv"][rows], dtype=np.float32))
        bonus = 0.1 * np.maximum(0, 1 - abs(scope["_pmass"][rows] - mass[mid]) / mass[mid] * 1e5)
        for arm, source in (("observed", mid), ("donor", donors[mid])):
            score = (vec @ grouped[source] / 6).astype(float) + bonus
            rr = rank25(scope["_smis"][rows], score, canonical)
            ranked[arm].extend((mid, k, r) for k, r in rr.items())
    heads = read(check["heads"])
    tails = pd.read_parquet(check["tails"])
    native = {}
    for mid, smiles in pd.read_csv(check["base"], keep_default_na=False).itertuples(index=False):
        lst = [canonical(s) for s in smiles.split(";") if s]
        add = tails[tails.molecule_id.eq(mid)]
        record = {"ice": canonical(heads[mid]) if mid in heads else None,
                  "tail": [g.metric_key.tolist() for _, g in add.groupby("rank", sort=True)]}
        native[mid] = apply(lst, record, "ice_tail")
    out = {"native": native}
    for limit in (10, 25):
        forward = []
        for source in ("fresh", "isdb"):
            df = pd.read_parquet(check[source])
            forward.append(votes(df[df.score.gt(0)], limit, rank="rank_high"))
        for arm, rows in ranked.items():
            dr = votes(pd.DataFrame(rows, columns=["molecule_id","metric_key","pos"]), limit, rank="pos")
            evidence = pd.concat([*forward, dr], axis=1).fillna(0)
            combined = 0.7 * (evidence.iloc[:, :2].mean(axis=1) + evidence.iloc[:, 2])
            changes = {}
            for mid, lst in native.items():
                first = lst[:5]
                if len(first) < 2:
                    continue
                u = np.array([np.log(26 / (i+1)) + combined.get((mid, k), 0.0) for i, k in enumerate(first)])
                winners = np.flatnonzero(np.isclose(u, u.max(), rtol=0, atol=1e-12))
                if len(winners) == 1 and winners[0] > 0:
                    changes[mid] = first[int(winners[0])]
            out[f"{arm}_{limit}"] = changes
    path = OUT / "decisions.json"
    save(path, out)
    save(OUT / "freeze.json", {"files": {k:digest(v) for k,v in check.items()}, "decisions":digest(path),
                               "code":digest(Path(__file__)), "protocol":digest(HERE/"MFSA.md"),
                               "embeddings":digest(embedding), "donors":donors})


def evaluate():
    path = OUT / "decisions.json"
    assert digest(path) == read(OUT / "freeze.json")["decisions"]
    assert digest(BASE / "labels.json") == read(BASE / "cohort_manifest.json")["labels_sha256"]
    gold = pd.read_json(BASE / "labels.json").set_index("molecule_id")
    frozen = read(path)
    native = frozen.pop("native")
    assert set(native) == set(gold.index)
    result = {}
    for arm, changes in frozen.items():
        rows = []
        for mid, old in native.items():
            k = changes.get(mid)
            new = old
            if k is not None:
                i = old.index(k)
                new = [k, *old[:i], *old[i+1:]]
            a, b = rank(old,gold.at[mid,"truth_metric_key"]), rank(new,gold.at[mid,"truth_metric_key"])
            rows.append(dict(mid=mid,name=gold.at[mid,"name"],original_rank=a,final_rank=b,insertions=int(k is not None)))
        df = pd.DataFrame(rows)
        result[arm] = summarize(df)
        result[arm]["gains"] = df[df.final_rank.eq(1)&df.original_rank.ne(1)].name.tolist()
        result[arm]["losses"] = df[df.final_rank.ne(1)&df.original_rank.eq(1)].name.tolist()
    save(OUT / "results.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    freeze()
    evaluate()
