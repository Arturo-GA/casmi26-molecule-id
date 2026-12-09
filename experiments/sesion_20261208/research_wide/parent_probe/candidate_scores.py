"""Export every derivative's product cosine before filtering the pool or top 25."""

import argparse
import json

import pandas as pd

from census import HERE, inputs, load_embedded, sha
from replay import required_profiles
from simulate import PANELS, write


def run(panel):
    source = HERE / f"{panel}_blind_generation.json"
    blind, hashes = inputs(panel)
    generation = json.loads(source.read_bytes())
    assert generation["sha256"] == hashes
    c = load_embedded()
    q = pd.read_parquet(blind)
    h = q[q.adduct.eq(c.HPLUS)]
    queries = {m: list(zip(g.precursor_mz, g.ms2_mzs, g.ms2_normalized_intensities, strict=True))[:c.Q_ROWS]
               for m, g in h.groupby("molecule_id", sort=True)}
    profiles, hashes = required_profiles(generation["records"])
    output = []
    for row in generation["records"]:
        mid = row["molecule_id"]
        scans = queries[mid]
        qc = c.L.ps_consensus(scans)
        for plain, candidate in row["products"].items():
            smiles = candidate["smiles"]
            product = c.sim_consensus(smiles, profiles[smiles])
            score, matched = c.L.ps_modcos(qc, product, shifted=False) if qc is not None and product is not None else (0, 0)
            output.append(dict(molecule_id=mid, plain_key=plain, smiles=smiles,
                               score=float(score if matched >= c.L.PS_MINM else 0), matched_peaks=matched,
                               parent_ev=candidate["parent_ev"], parent_rank=candidate["parent_rank"],
                               neutral_mass_observed=c.target_mass(scans), has_triplet=profiles[smiles] is not None))
    scores = pd.DataFrame(output).sort_values(["molecule_id", "score", "parent_ev", "smiles"],
                                               ascending=[True, False, False, True], kind="stable")
    old = HERE / f"{panel}_probe_ranked_blind.json"
    if old.is_file():
        before = json.loads(old.read_bytes())["arms"]["probe"]
        exact = scores.set_index(["molecule_id", "smiles"]).score.to_dict()
        assert all(exact[mid, row["smiles"]] == row["s_sim"] for mid, rows in before.items() for row in rows)
    path = HERE / f"{panel}_candidate_scores_blind.parquet"
    if path.exists():
        raise FileExistsError(path)
    scores.to_parquet(path, index=False)
    assert len(scores) == sum(len(r["products"]) for r in generation["records"])
    write(path.with_suffix(".receipt.json"), dict(file_sha256=sha(path), generation_sha256=sha(source),
          runner_sha256=sha(HERE / "candidate_scores.py"), profile_batches=hashes, rows=len(scores)))
    print(panel, len(scores), sha(path), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=PANELS)
    run(p.parse_args().panel)
