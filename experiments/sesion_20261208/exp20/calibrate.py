"""Fit a spectral reliability model on NIH standards and freeze target predictions."""
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIM = ROOT / "exp01/results"
PANELS = {"rypar": ROOT / "exp03/panel", "ciead": ROOT / "exp03/panel/ciead",
          "myco": ROOT / "exp07/myco_panel"}
FEATURES = ["score", "gap", "log_rank", "log_count", "mean", "std", "positive_fraction"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def features(rows):
    rows = rows.dropna(subset=["metric_key"]).sort_values(
        ["molecule_id", "score", "smiles"], ascending=[True, False, True], kind="stable")
    rows = rows.drop_duplicates(["molecule_id", "metric_key"]).copy()
    groups = rows.groupby("molecule_id").score
    rows["log_rank"] = np.log(groups.rank(method="max", ascending=False))
    rows["log_count"] = np.log(groups.transform("size"))
    rows["mean"] = groups.transform("mean")
    rows["std"] = groups.transform("std", ddof=0)
    rows["positive_fraction"] = rows.score.gt(0).groupby(rows.molecule_id).transform("mean")
    maximum = groups.transform("max")
    second = rows.groupby("molecule_id").nth(1).set_index("molecule_id").score
    best_rival = np.where(rows.score.eq(maximum), rows.molecule_id.map(second).fillna(0), maximum)
    rows["gap"] = rows.score - best_rival
    return rows


def holdout(smiles):
    mol = Chem.MolFromSmiles(smiles)
    core = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    return int(sha256(core.encode()).hexdigest(), 16) % 5 == 0


def fit():
    train = pd.read_parquet(SIM / "nihnp_lotus.parquet").rename(
        columns={"query_raw_key": "molecule_id", "source_smiles": "smiles"})
    queries = pd.read_parquet(SIM / "nihnp_queries.parquet").rename(columns={"query_raw_key": "molecule_id"})
    with sqlite3.connect((SIM / "metric_keys.sqlite").as_uri() + "?mode=ro", uri=True) as connection:
        keys = dict(connection.execute("SELECT s,k FROM metric"))
    queries["truth"] = queries.truth_smiles.map(keys)
    assert queries.truth.notna().all() and queries.molecule_id.is_unique
    excluded = set().union(*(pd.read_json(p / "labels.json").truth_metric_key for p in PANELS.values()))
    clean = queries.loc[~queries.truth.isin(excluded)].copy()
    clean["held"] = clean.truth_smiles.map(holdout)
    train["metric_key"] = train.smiles.map(keys)
    lookup = clean.set_index("molecule_id")
    rows = features(train[train.molecule_id.isin(lookup.index)])
    rows["held"] = rows.molecule_id.map(lookup.held)
    rows["true"] = rows.metric_key.eq(rows.molecule_id.map(lookup.truth))
    seen = rows[~rows.held]
    validation = rows[rows.held].copy()
    model = HistGradientBoostingClassifier(max_iter=75, max_leaf_nodes=8, learning_rate=0.08,
                                           min_samples_leaf=40, early_stopping=False, random_state=2608)
    model.fit(seen[FEATURES], seen.true)
    validation["p"] = model.predict_proba(validation[FEATURES])[:, 1]
    report = {"original_queries": len(queries), "overlap_excluded": len(queries) - len(clean),
              "training_queries": int((~clean.held).sum()), "validation_queries": int(clean.held.sum()),
              "training_rows": len(seen), "validation_rows": len(validation), "thresholds": {}}
    for cutoff in (0.20, 0.60):
        selected = validation[validation.score.gt(0) & validation.p.ge(cutoff)]
        report["thresholds"][str(cutoff)] = {"candidates": len(selected), "correct": int(selected.true.sum()),
                                             "expected_correct": float(selected.p.sum())}
    return model, report


def main():
    RDLogger.DisableLog("rdApp.*")
    receipt = HERE / "freeze.json"
    if receipt.is_file():
        record = json.loads(receipt.read_bytes())
        if any(digest(HERE / n) != h for n, h in record["artifacts"].items()):
            raise ValueError("Frozen experiment changed")
        print("Verified existing freeze", flush=True)
        return
    model, report = fit()
    model_path = HERE / "nih_reliability.joblib"
    joblib.dump(model, model_path)
    artifacts = [model_path, HERE / "PROTOCOL.md", Path(__file__).resolve()]
    inputs = {}
    for panel in PANELS:
        path = SIM / "novel" / f"{panel}_lotus_ranked.parquet"
        inputs[panel] = digest(path)
        rows = features(pd.read_parquet(path))
        rows = rows[rows.score.gt(0)].sort_values(["molecule_id", "metric_key"]).copy()
        rows["p"] = model.predict_proba(rows[FEATURES])[:, 1]
        rng = np.random.default_rng(2608)
        rows["permuted"] = rows.groupby("molecule_id").p.transform(lambda x: rng.permutation(x))
        out = HERE / f"{panel}_blind.parquet"
        rows[["molecule_id", "metric_key", "p", "permuted"]].to_parquet(out, index=False)
        artifacts.append(out)
    report["artifacts"] = {p.name: digest(p) for p in artifacts}
    report["inputs"] = inputs
    receipt.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
