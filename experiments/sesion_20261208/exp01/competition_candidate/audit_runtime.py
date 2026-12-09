"""Validate candidate packaging and the postprocessor without invoking Kaggle."""

import ast
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "runtime"))
from apply_consensus import canonical, insert


def archives():
    ice = HERE.parent / "data" / "ice"
    ice_zip = ice.with_name("casmi26-parent-sim.zip")
    with ZipFile(ice_zip) as book:
        build = json.loads(book.read("BUILD.json"))
        assert build == json.loads((ice / "BUILD.json").read_bytes())
        assert set(book.namelist()) == set(build["sha256"]) | {"BUILD.json"}
        for name, digest in build["sha256"].items():
            with book.open(name) as handle:
                assert file_digest(handle, "sha256").hexdigest() == digest
            with (ice / name).open("rb") as handle:
                assert file_digest(handle, "sha256").hexdigest() == digest
    offsets = np.load(ice / "par_off.npy", mmap_mode="r")
    assert offsets.shape == (build["universo"] + 1,)
    assert offsets[0] == 0 and offsets[-1] == build["picos"]
    assert sum(np.diff(offsets) > 0) == build["con_consenso"]
    assert pq.read_metadata(ice / "parents.parquet").num_rows == build["universo"]
    lotus = json.loads((HERE / "isdb_manifest.json").read_bytes())
    path = HERE / "dataset" / lotus["file"]
    with path.open("rb") as handle:
        assert file_digest(handle, "sha256").hexdigest() == lotus["sha256"]
    with ZipFile(path) as book:
        assert set(book.namelist()) == set(lotus["index_sha256"]) | {"source.json"}
        source = json.loads(book.read("source.json"))
        assert all(source[key] == lotus[key] for key in ("source", "license", "version"))
        for name, digest in lotus["index_sha256"].items():
            with book.open(name) as handle:
                assert file_digest(handle, "sha256").hexdigest() == digest
    return build


def notebook():
    path = next((HERE / "kernel").glob("*/*.ipynb"))
    original = next((ROOT / "baseline" / "kaggle_v1").glob("*.ipynb"))
    origin_bytes = original.read_bytes()
    assert sha256(origin_bytes).hexdigest() == "69a1ae445005887b6e0d622436d09770d1ebd2b2ac977ed78e78747f0737c239"
    candidate = json.loads(path.read_bytes())
    assert candidate["cells"][:-1] == json.loads(origin_bytes)["cells"]
    source = "".join(candidate["cells"][-1]["source"])
    tree = ast.parse(source)
    assignments = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body[:4]}
    assert (assignments["_simarm"], assignments["_simwhere"]) == ("agreement", "tail")
    for name, source in assignments["_simmodules"].items():
        compile(source, name, "exec")
        assert source == (HERE / "runtime" / name).read_text(encoding="utf-8")


def slot_examples():
    old = ["C" * i for i in range(1, 26)]
    base = ";".join(old)
    plan = lambda rows: pd.DataFrame(rows, columns=["smiles", "rank"])
    assert insert(base, plan([("[CH4]", 1)]), "tail") == base
    assert insert(base, plan([("CO", 1)]), "tail").split(";") == old[:-1] + ["CO"]
    assert insert(base, plan([("CO", 1)]), "fifth").split(";") == old[:4] + ["CO"] + old[4:-1]
    tie = plan([("CCO", 1), ("CCN", 1), ("COO", 1), ("COC", 1)])
    assert insert(base, tie, "tail") == base
    tied_second = plan([("CCO", 1), *[(s, 2) for s in ("CCN", "COO", "COC")]])
    assert insert(base, tied_second, "tail").split(";") == old[:-1] + ["CCO"]
    top_tied = plan([("CCO", 1), ("CCN", 1)])
    expected = old[:-2] + sorted(["CCO", "CCN"], key=canonical)
    assert insert(base, top_tied, "fifth").split(";") == expected
    existing_in_tie = plan([("OCC", 1), ("CCO", 1), ("CCN", 1)])
    assert insert(base, existing_in_tie, "tail").split(";") == expected


def visible_lists():
    before = pd.read_csv(ROOT / "baseline/kaggle_v1_outputs/submission.csv", dtype=str)
    after = pd.read_csv(HERE / "audit/visible_tail.csv", dtype=str)
    proposals = pd.read_parquet(HERE / "audit/visible_proposals.parquet").set_index("molecule_id")
    assert list(before.columns) == list(after.columns) == ["molecule_id", "smiles"]
    assert before.molecule_id.is_unique and before.molecule_id.equals(after.molecule_id)
    changed = 0
    for row, rewritten in zip(before.itertuples(index=False), after.smiles, strict=True):
        old = row.smiles.split(";")
        new = rewritten.split(";")
        assert 0 < len(new) <= 25
        assert canonical(new[0]) == canonical(old[0])
        if row.smiles == rewritten:
            continue
        changed += 1
        assert proposals.loc[row.molecule_id, "rank"] == 1
        assert new[:-1] == old[:24]
        assert canonical(new[-1]) == canonical(proposals.loc[row.molecule_id, "smiles"])
        assert canonical(new[-1]) not in {canonical(smiles) for smiles in old}
    return dict(visible_rows=len(before), proposed=len(proposals), changed=changed,
                unchanged_leader=len(before), bytes_digest=sha256((HERE / "audit/visible_tail.csv").read_bytes()).hexdigest())


def main():
    build = archives()
    notebook()
    slot_examples()
    print(json.dumps({"catalogue_rows": build["universo"], "rows_with_spectrum": build["con_consenso"],
                      "peaks": build["picos"], "n_source_paths": len(build["fuentes"]),
                      "source_attribution_per_row_in_parquet": False,
                      "verified_archives": 2, "slot_examples_passed": 7,
                      "visible": visible_lists()}, indent=2))


if __name__ == "__main__":
    main()
