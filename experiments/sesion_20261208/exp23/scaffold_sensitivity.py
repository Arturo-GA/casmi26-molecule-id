"""Describe the dependence of a fixed policy's gain on scaffold families."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from compare import PANELS, digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def family(smiles):
    scaffold = MurckoScaffold.GetScaffoldForMol(Chem.MolFromSmiles(smiles))
    if not scaffold.GetNumAtoms():
        return "acyclic"
    return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold), isomericSmiles=False)


def run():
    summary = {}
    for panel, (source, _) in PANELS.items():
        path = HERE / f"{panel}_pairs.csv"
        if not path.exists():
            continue
        labels = pd.read_json(ROOT / source / "labels.json").set_index("molecule_id")
        labels["family"] = labels.smiles.map(family)
        pairs = pd.read_csv(path)
        summary[panel] = {}
        for name, values in pairs.groupby("policy"):
            if name not in {"mist", "ice_tail"}:
                continue
            delta = (1 / values.final_rank.where(values.final_rank.gt(0), np.inf)
                     - 1 / values.original_rank.where(values.original_rank.gt(0), np.inf))
            groups = pd.DataFrame({"family": values.molecule_id.map(labels.family), "delta": delta}).groupby("family").delta.agg(["size", "sum"])
            largest = groups["sum"].idxmax()
            remaining = values.molecule_id.map(labels.family).ne(largest)
            rng = np.random.default_rng(20261208)
            draws = rng.integers(len(groups), size=(10000, len(groups)))
            scores = groups["sum"].to_numpy()[draws].sum(axis=1) / groups["size"].to_numpy()[draws].sum(axis=1)
            stats = dict(molecules=len(values), generic_scaffolds=len(groups), positive_families=int((groups["sum"] > 0).sum()),
                         negative_families=int((groups["sum"] < 0).sum()), delta_mrr=float(delta.mean()),
                         ci95_generic_family=np.quantile(scores,[0.025,0.975]).tolist(), largest_positive_scaffold=largest,
                         positive_contributors_in_largest=values.loc[~remaining & delta.gt(0), "name"].tolist(),
                         absent_largest_family_n=int(remaining.sum()), delta_absent_largest_family=float(delta[remaining].mean()),
                         pairs_sha256=digest(path))
            summary[panel][name] = stats
    (HERE / "family_sensitivity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for panel, policies in summary.items():
        s = policies["ice_tail"]
        print(panel, s["generic_scaffolds"], s["positive_families"], s["negative_families"], s["ci95_generic_family"],
              s["positive_contributors_in_largest"], s["delta_absent_largest_family"], flush=True)


if __name__ == "__main__":
    run()
