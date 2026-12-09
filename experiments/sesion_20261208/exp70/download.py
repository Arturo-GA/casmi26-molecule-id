"""Reuse verified public windows and retrieve the fixed cohort's remaining windows."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import sys

from cohort import HERE, ROOT, first

sys.path.insert(0, str(ROOT / "exp68"))
import fetch


def cached(model, pair):
    stem = "_".join(pair)
    if model == "iceberg":
        for dir_name in ("cache", "extension", "confirmation"):
            path = ROOT / "exp61/atlas" / dir_name / (stem + ".receipt.json")
            if path.exists():
                row = first.read(path)
                if row["state"] == "complete" and row["summary"]["compression"] == "plain":
                    return dict(state="complete", file=(path.parent / row["raw"]).relative_to(ROOT).as_posix(),
                                sha256=row["files"][row["raw"]])
    elif model == "glacier":
        path = ROOT / "exp68/raw" / (stem + ".json")
        if path.exists() and (row := first.read(path))["state"] == "complete":
            return dict(state="complete", file=path.with_suffix(".mgf").relative_to(ROOT).as_posix(),
                        sha256=row["sha256"])
    return None


def retrieve(pair, model):
    known = cached(model, pair)
    if known:
        return known
    folder = HERE / model
    folder.mkdir(exist_ok=True)
    result = fetch.download(pair, model=model, cache=folder)
    if result["state"] == "complete":
        result["file"] = (folder / ("_".join(pair) + ".mgf")).relative_to(ROOT).as_posix()
    return result


def main(model):
    import json
    path = HERE / "cohort.json"
    assert first.sha(path) == first.read(HERE / "cohort_freeze.json")["cohort"]
    pairs = sorted({(r["formula"], r["sign"]) for g in first.read(path).values() for r in g.values()})
    with ThreadPoolExecutor(max_workers=1) as pool:
        records = dict(zip(("_".join(p) for p in pairs), pool.map(partial(retrieve, model=model), pairs)))
    (HERE / (model + "_downloads.json")).write_text(json.dumps(records, indent=2), encoding="utf8")
    if any(r["state"] == "failed" for r in records.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    for model_choice in sys.argv[1:]:
        try:
            main(model_choice)
        except SystemExit:
            if model_choice == sys.argv[-1]:
                raise
