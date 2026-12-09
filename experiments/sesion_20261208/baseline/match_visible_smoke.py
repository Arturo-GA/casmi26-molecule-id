"""Join v1 smoke queries to labeled train only by exact public spectrum equality."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def read_lists(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["molecule_id"]: row["smiles"].split(";") for row in csv.DictReader(handle)}


def exact_signature(row):
    return (
        row["precursor_mz"],
        row["adduct"],
        row["ionization_mode"],
        tuple(row["ms2_mzs"]),
        tuple(row["ms2_normalized_intensities"]),
    )


def main(repo):
    root = Path(__file__).resolve().parent
    data = repo / "data"
    outputs = root / "kaggle_v1_outputs"
    final = read_lists(outputs / "submission.csv")
    before = read_lists(outputs / "submission_pre_e160.csv")
    assert final == read_lists(outputs / "c2_real_dryrun.csv")
    test_fields = ["precursor_mz", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities"]
    visible = pq.read_table(data / "test.parquet", columns=["molecule_id", "spectrum_id", *test_fields])
    assert set(final) == set(visible["molecule_id"].to_pylist()) == set(before)
    processed = {query for query, candidates in final.items() if len(candidates) == 25}
    assert len(processed) == 12 and all(len(before[query]) == 25 for query in processed)
    smoke = visible.filter(pc.is_in(visible["molecule_id"], value_set=pa.array(sorted(processed), type=pa.large_string())))
    source_spectra = defaultdict(list)
    for row in smoke.to_pylist():
        source_spectra[exact_signature(row)].append((row["molecule_id"], row["spectrum_id"]))
    precursors = pa.array(sorted(set(smoke["precursor_mz"].to_pylist())))
    train = pq.ParquetFile(data / "train.parquet")
    evidence = defaultdict(set)
    first_index = 0
    for group in range(train.num_row_groups):
        masses = train.read_row_group(group, columns=["precursor_mz"], use_threads=False)
        relevant = pc.is_in(masses["precursor_mz"], value_set=precursors)
        if pc.any(relevant).as_py():
            local_indices = pc.indices_nonzero(relevant)
            rows = train.read_row_group(group, columns=[*test_fields, "inchikey14", "normalized_smiles", "ingest_lib"], use_threads=False)
            for index, row in zip(local_indices.to_pylist(), rows.take(local_indices).to_pylist(), strict=True):
                for query, spectrum in source_spectra.get(exact_signature(row), []):
                    if row["inchikey14"] and row["normalized_smiles"]:
                        evidence[query].add((row["inchikey14"], row["normalized_smiles"], spectrum,
                                             index + first_index, row["ingest_lib"]))
        first_index += len(masses)

    with (root / "visible_smoke_matches.csv").open("w", encoding="utf-8", newline="") as handle:
        matches = csv.writer(handle)
        matches.writerow(["query_id", "spectrum_id", "train_index_zero_based", "train_source", "query_raw_key", "train_smiles"])
        for query, hits in sorted(evidence.items()):
            matches.writerows((query, spectrum, index, lib, key, smiles)
                              for key, smiles, spectrum, index, lib in sorted(hits))

    sys.path.insert(0, str(repo / "tools"))
    from metric_key import metric_key

    with (root / "visible_smoke_top25.csv").open("w", encoding="utf-8", newline="") as handle:
        output = csv.writer(handle)
        output.writerow(["query_id", "label_status", "query_raw_key", "query_metric_key", "exact_matching_spectra", "arm", "rank", "candidate_smiles"])
        summary = Counter()
        for query in sorted(processed):
            hits = evidence[query]
            raw_keys = {hit[0] for hit in hits}
            metric_keys = {metric_key(hit[1]) for hit in hits}
            matched = len({hit[2] for hit in hits})
            unique = len(raw_keys) == 1 and len(metric_keys) == 1 and None not in metric_keys
            status = "exact_unique" if unique else ("ambiguous" if hits else "no_exact_match")
            summary[status] += 1
            raw = next(iter(raw_keys)) if unique else ""
            metric = next(iter(metric_keys)) if unique else ""
            for name, candidates in [("pre_e160", before[query]), ("final", final[query])]:
                output.writerows((query, status, raw, metric, matched, name, rank, smiles)
                                 for rank, smiles in enumerate(candidates, 1))
    print(f"Processed {len(processed)} queries and {len(smoke)} visible spectra. Label evidence: {dict(summary)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
