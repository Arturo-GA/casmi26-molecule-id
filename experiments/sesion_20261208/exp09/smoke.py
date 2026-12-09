"""Exercise boundary ties, fixed scores, and safe tail insertion."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "runtime"))
from run import Catalogue, append_tail, make_predictions, select


def main():
    smiles = ["C" * i for i in range(1, 15)]
    mz = np.full(14, 47.0)
    off = np.arange(15)
    weights = np.ones(14)
    query = {"q": [(100.0, np.array([47.0]), np.array([1.0]))]}
    large = Catalogue(np.full(14, 100.0), smiles, off, mz, weights)
    assert select(query, large)["q"]["status"] == "boundary_tie_over_cap"
    limited = Catalogue(np.full(14, 100.0), smiles, off, mz, np.where(np.arange(14) < 6, 1, 0))
    result = select(query, limited)["q"]
    assert result["status"] == "selected" and len(result["candidates"]) == 6
    profiles = {c["smiles"]: [[[47.0], [1.0]]] * 3 for c in result["candidates"]}
    preds, audit = make_predictions(query, {"q": result}, profiles)
    assert not preds and audit[0]["lotus"] is None and audit[0]["ice"] is None
    with TemporaryDirectory(dir=HERE) as tmp:
        target = Path(tmp)
        p = target / "base.csv"
        q = target / "out.csv"
        old = ["C" * i for i in range(1, 26)]
        pd.DataFrame(dict(molecule_id=["q", "r"], smiles=[";".join(old)] * 2)).to_csv(p, index=False)
        assert append_tail(p, {"q": "CO", "r": "[CH4]"}, q) == 1
        actual = pd.read_csv(q).smiles
        assert actual.iloc[0].split(";") == old[:24] + ["CO"] and actual.iloc[1].split(";") == old
    print("Passed complete and oversized ties, tied leaders, canonical duplicates and tail insertion.")


if __name__ == "__main__":
    main()
