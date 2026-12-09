"""Compare true, flattened and permuted MS³ reference branches against blinded MS²."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
from math import isfinite, sqrt
from pathlib import Path

import pyarrow.parquet as pq

from trees import DATA, digest

PPM = 10e-6
TOL = 0.01
WEIGHT = 0.25


def unit_peaks(peaks):
    peaks = sorted(peaks)
    norm = sqrt(sum(i*i for _, i in peaks))
    if not norm:
        return (), ()
    return tuple(m for m, _ in peaks), tuple(i / norm for _, i in peaks)


def normalized(peaks, max_mz=float("inf")):
    return unit_peaks((m, sqrt(i)) for m, i in peaks if isfinite(m) and isfinite(i) and 0 < m < max_mz and i > 0)


def cosine(ref, query):
    rm, ri = ref
    qm, qi = query
    pairs = []
    for i, mass in enumerate(rm):
        start = bisect_left(qm, mass - TOL)
        stop = bisect_right(qm, mass + TOL)
        for j in range(start, stop):
            pairs.append((ri[i] * qi[j], i, j))
    used_ref, used_query = set(), set()
    score = 0
    for product, i, j in sorted(pairs, reverse=True):
        if i not in used_ref and j not in used_query:
            score += product
            used_ref.add(i)
            used_query.add(j)
    return score


def pooled(branches, weights):
    bins = {}
    for (masses, intensities), weight in zip(branches, weights, strict=True):
        if not weight:
            continue
        for mass, intensity in zip(masses, intensities, strict=True):
            bin_id = round(mass / TOL)
            value = intensity * weight
            if bin_id not in bins or value > bins[bin_id][1]:
                bins[bin_id] = mass, value
    return unit_peaks(bins.values())


def parent_intensity(parent, query):
    masses, intensities = query
    start = bisect_left(masses, parent - TOL)
    stop = bisect_right(masses, parent + TOL)
    return max(intensities[start:stop], default=0.0)


class Bank:
    def __init__(self, path):
        self.entries = defaultdict(list)
        with path.open(encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                tree = json.loads(line)
                self.entries[tree["adduct"]].append((tree["precursor"], index, tree))
        self.masses = {}
        for adduct, entries in self.entries.items():
            entries.sort()
            self.masses[adduct] = [mass for mass, _, _ in entries]

    def window(self, adduct, precursor):
        items = self.entries.get(adduct, [])
        masses = self.masses.get(adduct, [])
        return items[bisect_left(masses, precursor * (1-PPM)):bisect_right(masses, precursor * (1+PPM))]


def rank(bank, scans):
    grouped = defaultdict(list)
    for scan in scans:
        precursor = scan["precursor_mz"]
        query = normalized(zip(scan["ms2_mzs"], scan["ms2_normalized_intensities"], strict=True), precursor - 1.5)
        best = {}
        for _, index, tree in bank.window(scan["adduct"], precursor):
            base = cosine(normalized(tree["root_peaks"]), query)
            key = tree["key"]
            if key not in best or (base, -index) > best[key][:2]:
                best[key] = base, -index, tree
        for key, (base, _, tree) in best.items():
            branches = [normalized(branch["peaks"]) for branch in tree["branches"]]
            true_weights = [parent_intensity(branch["parent"], query) for branch in tree["branches"]]
            offset = len(branches) // 2
            perm_weights = true_weights[offset:] + true_weights[:offset]
            flat = cosine(pooled(branches, [1] * len(branches)), query)
            real = cosine(pooled(branches, true_weights), query)
            permuted = cosine(pooled(branches, perm_weights), query)
            grouped[key].append(dict(formula=tree["formula"], ms2=base, flat=base + WEIGHT*flat,
                                     tree=base + WEIGHT*real, permuted=base + WEIGHT*permuted,
                                     branches=len(branches), anchors=sum(v > 0 for v in true_weights),
                                     adduct=scan["adduct"], feature_id=tree["feature_id"], root_scan=tree["root_scan"]))
    return [{"key": key, "views": views} for key, views in sorted(grouped.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trees", type=Path, default=DATA / "trees.jsonl")
    args = parser.parse_args()
    bank = Bank(args.trees)
    queries = defaultdict(list)
    for row in pq.read_table(args.query).to_pylist():
        queries[row["molecule_id"]].append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8", newline="\n") as handle:
        for index, (identifier, scans) in enumerate(sorted(queries.items()), 1):
            handle.write(json.dumps(dict(molecule_id=identifier, candidates=rank(bank, scans)), separators=(",", ":")) + "\n")
            if index % 100 == 0:
                print(f"{index}/{len(queries)} blinded queries", flush=True)
    pending.replace(args.output)
    report = dict(query_sha256=digest(args.query), trees_sha256=digest(args.trees),
                  predictions_sha256=digest(args.output), queries=len(queries))
    args.output.with_suffix(".manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
