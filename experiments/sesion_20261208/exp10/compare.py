"""Compare independent experimental extract evidence on frozen blind panels."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "exp05"), str(ROOT / "exp05" / "competition_candidate")]
from occurrences import bound
from pf_index import candidate_indices
from pilot import MIN_MATCHED, MIN_SCORE, bounds, genescore, match, panel_queries


def genus_by_material(entries):
    genera = defaultdict(set)
    for entry in entries:
        if entry["genus"]:
            genera[entry["material"]].add(entry["genus"])
    return {material: next(iter(values)) for material, values in genera.items() if len(values) == 1}


def permute(genera, seed):
    materials = sorted(genera)
    names = [genera[material] for material in materials]
    random.Random(seed).shuffle(names)
    return dict(zip(materials, names))


def best_by_genus(rows, genera):
    retained = {}
    for row in rows:
        material = row["sample"]
        if material in genera and (material not in retained or (row["cosine"], row["signature"]) > (
                retained[material]["cosine"], retained[material]["signature"])):
            retained[material] = row
    by_genus = defaultdict(list)
    for material, row in retained.items():
        by_genus[genera[material]].append(row)
    return by_genus


def shared_genus(pf_rows, kp_rows, pf_genera, kp_genera):
    pf = best_by_genus(pf_rows, pf_genera)
    kp = best_by_genus(kp_rows, kp_genera)
    eligible = {}
    for genus in sorted(pf.keys() & kp.keys()):
        pairs = [(left, right) for left in pf[genus] for right in kp[genus]
                 if left["signature"] != right["signature"]]
        if pairs:
            left, right = max(pairs, key=lambda pair: (min(pair[0]["cosine"], pair[1]["cosine"]),
                              pair[0]["sample"], pair[1]["sample"], pair[0]["signature"], pair[1]["signature"]))
            eligible[genus] = {"pf": left, "kp": right, "pf_materials": len(pf[genus]), "kp_materials": len(kp[genus])}
    return {"genus": next(iter(eligible)) if len(eligible) == 1 else None, "support": eligible}


def kp_matches(path, extracts, index):
    spectra = pq.ParquetFile(path)
    evidence = defaultdict(dict)
    mass = set()
    for batch in spectra.iter_batches(batch_size=32768):
        selected = candidate_indices(batch["precursor"].to_numpy(), batch["polarity"].to_pylist(), index)
        for row in batch.take(pa.array(selected)).to_pylist():
            sample = extracts[row["extract"]]
            mz = np.asarray(row["mz"])
            weight = np.asarray(row["weight"])
            for diagnosis in bounds(index, row["precursor"], row["polarity"]):
                unit = (diagnosis.panel, diagnosis.mid)
                mass.add(unit)
                if len(diagnosis.mz) < MIN_MATCHED or len(mz) < MIN_MATCHED:
                    continue
                score, n = match(diagnosis, mz, weight)
                if n < MIN_MATCHED or score < MIN_SCORE:
                    continue
                key = (sample["extract_id"], row["signature"])
                prior = evidence[unit].get(key)
                if prior is None or prior["cosine"] < score:
                    evidence[unit][key] = dict(sample=sample["material"], sample_file=sample["extract_id"],
                                              query_spectrum=diagnosis.spectrum_id, precursor=row["precursor"],
                                              adduct=row["adduct"], cosine=round(score, 8), n=n,
                                              signature=row["signature"], reference_scan=row["scan"])
    return mass, evidence


def compare(panels, kp_path, pf_path, pf_metadata, lotus, out):
    out.mkdir(parents=True, exist_ok=True)
    query_ids, index = panel_queries(panels)
    kp_extracts = json.loads((kp_path / "extracts.json").read_text(encoding="utf-8"))
    pf_extracts = json.loads(pf_metadata.read_text(encoding="utf-8"))
    pf_genera, kp_genera = genus_by_material(pf_extracts), genus_by_material(kp_extracts)
    pf_control, kp_control = permute(pf_genera, 20261207), permute(kp_genera, 20261208)
    mass, kp_evidence = kp_matches(kp_path / "spectra.parquet", kp_extracts, index)
    panel_stats = defaultdict(Counter)
    rows = (json.loads(line) for line in pf_path.read_text(encoding="utf-8").splitlines())
    diagnostics = out / "coverage.jsonl"
    seen = set()
    with diagnostics.open("w", encoding="utf-8") as handle:
        for pf in rows:
            unit = (pf["panel"], pf["molecule_id"])
            if unit[0] not in panels:
                continue
            if unit in seen or unit[1] not in query_ids[unit[0]]:
                raise ValueError(f"Unexpected molecule in frozen PF coverage: {unit}")
            seen.add(unit)
            kp_rows = list(kp_evidence.get(unit, {}).values())
            pf_rows = pf["matches"]
            kp = genescore(kp_rows, kp_genera, False)
            kp_shuffled = genescore(kp_rows, kp_control, False)
            cross = shared_genus(pf_rows, kp_rows, pf_genera, kp_genera)
            cross_shuffled = shared_genus(pf_rows, kp_rows, pf_control, kp_control)
            row = dict(panel=unit[0], molecule_id=unit[1], kp_mass=unit in mass, kp_matches=kp_rows,
                       pf=pf["anchored"], pf_shuffled=pf["anchored_shuffled"],
                       genus=kp, shuffled=kp_shuffled, anchored=cross, anchored_shuffled=cross_shuffled)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            stats = panel_stats[unit[0]]
            stats.update(queries=1, kp_mass=unit in mass, kp_spectral=bool(kp_rows),
                         both_spectral=bool(kp_rows and pf_rows), pf_spectral=bool(pf_rows))
            support = [name for name, result in (("pf", pf["anchored"]), ("kp", kp), ("cross", cross))
                       if result["genus"]]
            stats.update(support)
            if support:
                stats["overlap:" + "+".join(support)] += 1
            for label, result in (("pf_control", pf["anchored_shuffled"]), ("kp_control", kp_shuffled),
                                  ("cross_control", cross_shuffled)):
                stats[label] += bool(result["genus"])

    if seen != {(panel, mid) for panel, ids in query_ids.items() for mid in ids}:
        raise ValueError("Frozen PF coverage does not include every molecule in the blind inputs")

    bound(lotus, diagnostics, panels, Path(), out / "lotus_bound.json", out / "candidate_windows.jsonl")
    hashes = {item.name: hashlib.sha256(item.read_bytes()).hexdigest()
              for item in (diagnostics, out / "candidate_windows.jsonl", Path(__file__).with_name("PROTOCOL.md"))}
    input_hashes = {label: hashlib.sha256(path.read_bytes()).hexdigest()
                    for label, path in {**panels, "pf_coverage": pf_path, "pf_metadata": pf_metadata}.items()}
    summary = dict(kp_index=json.loads((kp_path / "index_summary.json").read_text(encoding="utf-8")),
                   panels=panel_stats, hashes=hashes, input_sha256=input_hashes)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kp-index", "pf-coverage", "pf-metadata", "lotus", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--queries", action="append", required=True, metavar="NAME=PARQUET")
    args = parser.parse_args()
    compare({key: Path(value) for key, value in (item.split("=", 1) for item in args.queries)},
            args.kp_index, args.pf_coverage, args.pf_metadata, args.lotus, args.out)
