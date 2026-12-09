"""Fit a candidate ranker on standards and freeze the predictions for three external panels."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "exp01"), str(ROOT / "exp15"), str(ROOT / "exp09/runtime")]
from audit_lists import PANELS, digest
from metric_key import metric_key
from retrieve import REPO, SUPPORTED, enveda_queries, external_queries

DATA = ROOT / "exp01/results"
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
FP = ["top_analog", "mean_analog", "max_product", "nearest_similarity"]
MODES = ("signals", "analogs", "donor")
identity = lru_cache(None)(metric_key)


@lru_cache(None)
def fingerprint(smiles):
    return GEN.GetFingerprint(Chem.MolFromSmiles(smiles))


@lru_cache(None)
def split(smiles):
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smiles))
    return int(sha256(scaffold.encode()).hexdigest(), 16) % 5


def reference_bank(nih, other, excluded):
    entries, dictionary = [], {}
    for frame, nih_subset in ((other, False), (nih, True)):
        for row in frame:
            smi = row["normalized_smiles"]
            if nih_subset and split(smi) != 0:
                continue
            key = identity(smi)
            if key is None or key in excluded or row["adduct"] not in SUPPORTED:
                continue
            index = dictionary.setdefault(key, (len(dictionary), smi))[0]
            entries.append(dict(row, ref=index))
    smiles = [s for _, s in dictionary.values()]
    order = sorted(range(len(smiles)), key=lambda i: (Descriptors.ExactMolWt(Chem.MolFromSmiles(smiles[i])), smiles[i]))
    permuted = list(smiles)
    for start in range(0, len(order), 12):
        block = order[start:start + 12]
        donors = np.roll(block, max(1, len(block) // 2))
        for target, donor in zip(block, donors, strict=True):
            permuted[target] = smiles[donor]
    return entries, smiles, permuted


def batch_vectors(rows):
    mz_bins, loss_bins, weights, pointers = [], [], [], [0]
    for row in rows:
        precursor = row["precursor_mz"]
        mz = np.asarray(row["ms2_mzs"], dtype=float)
        y = np.asarray(row["ms2_normalized_intensities"], dtype=float)
        use = (mz >= 35) & (mz < precursor - 1.5) & (y > 0) & np.isfinite(y)
        mz, y = mz[use], y[use]
        best = np.argsort(-y, kind="stable")[:60] if len(y) >= 4 else []
        mz_bins.extend(np.rint(mz[best] * 20).astype(int))
        loss_bins.extend(np.rint((precursor - mz[best]) * 20).astype(int))
        weights.extend(np.sqrt(y[best]))
        pointers.append(len(weights))
    def matrix(indices):
        return normalize(csr_matrix((np.asarray(weights, dtype=np.float32), indices, pointers),
                                    shape=(len(rows), 100000)), copy=False)
    return matrix(mz_bins), matrix(loss_bins)


def neighbors(scans, refs):
    result = defaultdict(dict)
    for mode in SUPPORTED:
        ref = [r for r in refs if r["adduct"] == mode]
        query = [r for r in scans if r["adduct"] == mode]
        if not ref or not query:
            continue
        peaks, losses = batch_vectors(ref)
        q_peaks, q_losses = batch_vectors(query)
        unique = np.array([r["ref"] for r in ref])
        count = int(unique.max()) + 1
        ref_mass = np.array([r["precursor_mz"] for r in ref])
        for start in range(0, len(query), 100):
            sl = slice(start, start + 100)
            score = ((q_peaks[sl] @ peaks.T + q_losses[sl] @ losses.T) * 0.5).toarray()
            for row, sim in zip(query[sl], score, strict=True):
                diff = abs(row["precursor_mz"] - ref_mass)
                sim[(diff < 5) | (diff > 200)] = 0
                strongest = np.zeros(count, dtype=np.float32)
                np.maximum.at(strongest, unique, sim)
                highest = np.argsort(-strongest, kind="stable")[:12]
                adjacent = result[row["inchikey14"]]
                for idx in highest[strongest[highest] > 0]:
                    adjacent[idx] = max(adjacent.get(idx, 0), float(strongest[idx]))
    return {mid: sorted(n.items(), key=lambda x: (-x[1], x[0]))[:12] for mid, n in result.items()}


def candidates(panel, cache):
    merged = None
    for name in ("lotus", "ice"):
        if panel in PANELS:
            df = pd.read_parquet(DATA / "novel" / f"{panel}_{name}_ranked.parquet")
        else:
            df = pd.read_parquet(DATA / f"{panel}_{name}.parquet").rename(columns={"query_raw_key":"molecule_id", "source_smiles":"smiles"})
            df["metric_key"] = df.smiles.map(cache)
            missing = df.metric_key.isna()
            if missing.any():
                df.loc[missing, "metric_key"] = df.loc[missing, "smiles"].map(identity)
        df = df.dropna(subset="metric_key").sort_values(["molecule_id","score","smiles"], ascending=[True,False,True])
        df = df.drop_duplicates(["molecule_id","metric_key"])
        groups = df.groupby("molecule_id").score
        df[name] = df.score
        df[name + "_rank"] = np.log1p(groups.rank(ascending=False, method="max"))
        rivals = df.groupby("molecule_id").nth(1).set_index("molecule_id").score
        top = groups.transform("max")
        df[name + "_margin"] = df.score - np.where(df.score == top, df.molecule_id.map(rivals).fillna(0), top)
        df[name + "_count"] = np.log1p(groups.transform("size"))
        df = df.set_index(["molecule_id","metric_key"])[["smiles",name,name+"_rank",name+"_margin",name+"_count"]]
        if merged is None:
            merged = df
        else:
            merged = merged.join(df.rename(columns={"smiles":"ice_smiles"}), how="outer")
            merged["smiles"] = merged.smiles.fillna(merged.pop("ice_smiles"))
    return merged.reset_index().sort_values(["molecule_id","metric_key"]).reset_index(drop=True)


def features(frame, by_id, sources, labels):
    out = np.full((len(frame), len(FP)), np.nan)
    for mid, group in frame.groupby("molecule_id", sort=False):
        nearby = by_id.get(mid, [])
        if not nearby:
            continue
        refs = [sources[i] for i, _ in nearby]
        weights = np.array([w for _, w in nearby])
        for i, smi in zip(group.index, group.smiles, strict=True):
            t = np.array(DataStructs.BulkTanimotoSimilarity(fingerprint(smi), refs))
            out[i] = [t[0], np.average(t, weights=weights**2), max(t*weights), weights[0]]
    frame[labels] = out


def leaders(frame, column):
    rows = frame.sort_values(["molecule_id",column,"metric_key"], ascending=[True,False,True])
    group = rows.groupby("molecule_id", sort=False)
    second = group.nth(1).set_index("molecule_id")[column]
    first = group.head(1).copy()
    first["gap"] = first[column] - first.molecule_id.map(second)
    return first[first.gap.gt(0)]


def run():
    RDLogger.DisableLog("rdApp.*")
    queries = {name: pd.read_parquet(DATA / f"{name}_queries.parquet") for name in ("nihnp", "np")}
    truth = {name: table.set_index("query_raw_key").truth_smiles.map(identity) for name,table in queries.items()}
    excluded = set().union(*(set(pd.read_json(d / "labels.json").truth_metric_key) for _,d in PANELS.values()))
    excluded.update(truth["np"])
    buckets = queries["nihnp"].set_index("query_raw_key").truth_smiles.map(split)
    buckets = buckets.loc[~truth["nihnp"].isin(excluded)]
    raw = external_queries(ROOT / "external/nihnp_ms2.jsonl")
    refs, real, donor = reference_bank(raw, external_queries(ROOT / "external/tuebingen_ms2.jsonl"), excluded)
    scans = {}
    eligible = set(buckets[buckets > 0].index)
    scans["nihnp"] = [r for r in raw if r["inchikey14"] in eligible]
    scans["np"] = enveda_queries(REPO)
    for name, (_, folder) in PANELS.items():
        q = pd.read_parquet(folder / "blind/casmi_blind_panel.parquet")
        scans[name] = q.rename(columns={"molecule_id":"inchikey14"}).to_dict("records")
    with sqlite3.connect((DATA / "metric_keys.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        cache = dict(db.execute("select s,k from metric"))
    bank = [fingerprint(s) for s in real]
    null = [fingerprint(s) for s in donor]
    panels = {}
    basecols = [n + suffix for n in ("lotus","ice") for suffix in ("","_rank","_margin","_count")]
    designs = {"signals":basecols, "analogs":basecols + FP, "donor":basecols + [f + "_donor" for f in FP]}
    summary = dict(reference_structures=len(real), reference_scans=len(refs), protocol=digest(HERE / "PROTOCOL.md"),
                   code=digest(Path(__file__)), training_queries=int((buckets >= 2).sum()), validation_nih=int((buckets == 1).sum()))
    for panel, rows in scans.items():
        frame = candidates(panel, cache)
        if panel == "nihnp":
            frame = frame[frame.molecule_id.isin(eligible)].reset_index(drop=True)
        matched = neighbors(rows, refs)
        for sources, columns in ((bank, FP), (null, [f + "_donor" for f in FP])):
            features(frame, matched, sources, columns)
        panels[panel] = frame
        print(panel, len(frame), "candidate rows", len(matched), "query neighborhoods", flush=True)
    full = panels["nihnp"]
    training = full[full.molecule_id.map(buckets) >= 2]
    labels = training.metric_key.eq(training.molecule_id.map(truth["nihnp"])).astype(int)
    summary["arms"] = {}
    for name in MODES:
        model = lgb.LGBMRanker(n_estimators=100, num_leaves=15, learning_rate=.04, random_state=31,
                               verbosity=-1, n_jobs=4, deterministic=True, force_col_wise=True)
        cols = designs[name]
        model.fit(training[cols], labels, group=training.groupby("molecule_id", sort=False).size().tolist())
        for frame in panels.values():
            frame[name] = model.predict(frame[cols])
        cal = leaders(panels["np"], name)
        cal["correct"] = cal.metric_key.eq(cal.molecule_id.map(truth["np"]))
        cutoffs = sorted(set(np.quantile(cal.gap, [0,.25,.50,.75]).tolist())) if len(cal) else []
        grid = [{"gap":v,"n":int(cal.gap.ge(v).sum()),"precision":float(cal.loc[cal.gap.ge(v),"correct"].mean())} for v in cutoffs]
        cutoff = next((r["gap"] for r in grid if r["n"] >= 20 and r["precision"] >= .60), None)
        val = leaders(full[full.molecule_id.map(buckets) == 1], name)
        summary["arms"][name] = dict(calibration=grid, cutoff=cutoff, calibration_queries=len(truth["np"]),
                                      held_nih_unique_correct=int(val.metric_key.eq(val.molecule_id.map(truth["nihnp"])).sum()),
                                      held_nih_unique_proposals=len(val))
    summary["files"] = {}
    for name in PANELS:
        target = HERE / f"{name}_blind.parquet"
        panels[name][["molecule_id","metric_key","smiles",*MODES]].to_parquet(target, index=False)
        summary["files"][target.name] = digest(target)
    (HERE / "freeze.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["arms"]), flush=True)


if __name__ == "__main__":
    run()
