"""Check every simulated candidate score in the three frozen mass windows."""
import os
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parent / "bank_numba_cache"))

import numpy as np
import pandas as pd

from prepare import BANK, HERE, PANELS, RUN, blind_queries, digest, load_json, metadata_catalogue, write_json
from score_blind import BLIND, by_identity, rank_source
from sim_core import Catalogue


def verify(folder):
    bank = load_json(folder / "bank.json")
    assert all(digest(folder / p) == h for p,h in bank["sha256"].items())
    assert all(digest(BANK / p) == h for p,h in bank["source_catalogue"].items())
    parent = metadata_catalogue()
    load = lambda name: np.load(folder / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    attempted, offsets = load("attempted"), load("offset")
    cat = Catalogue(parent.mass, parent.smiles, offsets, load("mz_centi").astype(np.float64)/100, load("weights"))
    selections = load_json(RUN / "selection.json")
    manifest = load_json(BLIND / "prediction_freeze.json")
    stats = {}
    for panel, choices in selections.items():
        queries, _ = blind_queries(panel)
        eligible = {}
        for mid, rows in choices.items():
            if rows:
                assert attempted[rows].all() and np.all(offsets[np.array(rows) + 1] > offsets[rows])
                eligible[mid] = queries[mid]
        scores = rank_source(eligible, {"pos":cat})
        assert scores.groupby("molecule_id").size().to_dict() == {mid:len(choices[mid]) for mid in eligible}
        ranked = by_identity(scores).set_index(["molecule_id","metric_key"]).sort_index()
        original = BLIND / panel / "fresh_ranked.parquet"
        assert digest(original) == manifest["panels"][panel]["files"][original.name]
        frozen = pd.read_parquet(original).set_index(["molecule_id","metric_key"]).sort_index()
        cols = ["smiles", "score", "rank_low", "rank_high"]
        pd.testing.assert_frame_equal(ranked[cols], frozen[cols], check_exact=True)
        stats[panel] = dict(identities=len(ranked), full_windows=len(eligible), original_sha256=digest(original))
        print(panel, stats[panel], flush=True)
    write_json(folder / "rank_parity.json", dict(bank_sha256=digest(folder / "bank.json"), panels=stats))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["validation", "full"])
    verify(HERE / "catalogue_cache" / ("bank_" + parser.parse_args().mode))
