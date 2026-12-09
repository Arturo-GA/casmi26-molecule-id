"""Construct protected promotions from each atlas's unique top scorer."""

import json
import pandas as pd

from rank_compared import HERE, ROOT, first


def guards():
    original = first.read(ROOT / "exp64/blind.json")
    cert = first.read(ROOT / "exp53/competition_candidate/native/prediction_freeze.json")
    protected = set()
    for panel, stamp in cert["panels"].items():
        paths = {p.split("/")[-1]: ROOT / p for p in stamp["inputs"]}
        for name in ("frozen_candidate_evidence.parquet", "submission_pre_n1c.csv"):
            path = paths[name]
            assert first.sha(path) == stamp["inputs"][path.relative_to(ROOT).as_posix()]
        evidence = pd.read_parquet(paths["frozen_candidate_evidence.parquet"], columns=["molecule_id", "library_max"])
        library = evidence.groupby("molecule_id").library_max.max().to_dict()
        before = pd.read_csv(paths["submission_pre_n1c.csv"], keep_default_na=False).set_index("molecule_id").smiles.to_dict()
        for mid, prediction in original[panel].items():
            base = prediction["baseline"]
            assert base
            previous = [s for s in before[mid].split(";") if s.strip()]
            if library.get(mid, 0) >= .90 or (previous and first.key(previous[0]) != base[0]) or base[0] != prediction["actual"]["frnet_ice_tail"][0]:
                protected.add(mid)
    return protected


def unique_top(ranks):
    winners = [k for k, r in ranks.items() if r == 1]
    return winners[0] if len(winners) == 1 else None


def main():
    protected = guards()
    seal = first.read(HERE / "freeze.json")
    out = {}
    for name, expected in seal["files"].items():
        path = HERE / "blind" / name
        assert first.sha(path) == expected
        for mid, row in first.read(path)["rows"].items():
            base = row["base"]
            entries = {}
            for source in ("real", "donor"):
                ice = unique_top(row[source]["itop"])
                glacier = unique_top(row[source]["gtop"])
                leaders = dict(ice=ice, glacier=glacier, consensus=ice if ice == glacier else None)
                for name, k in leaders.items():
                    entries[source + "_" + name] = k if k in base[1:5] and mid not in protected else None
            out[mid] = dict(panel=row["panel"], base=base, protected=mid in protected, promotions=entries)
    assert len(out) == 52
    (HERE / "head_freeze.json").write_text(json.dumps(dict(protocol=first.sha(HERE / "HEAD_PROTOCOL.md"),
                sources=first.sha(HERE / "freeze.json"), code=first.sha(HERE / "head.py"), rows=out), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
