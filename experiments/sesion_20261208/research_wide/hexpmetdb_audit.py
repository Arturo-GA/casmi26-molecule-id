"""Read the four public HExpMetDB supplement tables without launching the application."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from network_catalogue_audit import build_queries
from standards_feasibility import FILES
from verify_standard_ms2 import SelectiveRange


URL = "https://raw.githubusercontent.com/FangLabNTU/HExpMetDB/master/HExpMetDB_for_Win.zip"
ZIP_LENGTH = 17_292_592
MEMBERS = ("cyp450_AB.txt", "ecbased_AB.txt", "hgut_AB.txt", "phaseII_AB.txt")


def audit(queries, labels, metric_key):
    sorted_queries = sorted(queries, key=queries.get)
    masses = [queries[q] for q in sorted_queries]
    found, exact = defaultdict(set), defaultdict(set)
    receipts, raw_keys = {}, set()
    with SelectiveRange(URL, ZIP_LENGTH) as source, ZipFile(source) as bundle:
        for member in MEMBERS:
            counts, digest = Counter(), sha256()
            member_info = bundle.getinfo(member)
            with bundle.open(member_info) as handle:
                for line in handle:
                    digest.update(line)
                    fields = line.rstrip(b"\r\n").split(b"\t")
                    if len(fields) == 1:
                        continue
                    if fields[0] == b"Molecular_formula":
                        if fields[1:5] != [b"Major_Isotope_Mass", b"InChI", b"Synonyms", b"InChIKey"]:
                            raise ValueError(f"Unexpected {member} header")
                        continue
                    if len(fields) != 15 or not fields[2].startswith(b"InChI="):
                        counts["unparseable_rows"] += 1
                        continue
                    counts["product_rows"] += 1
                    raw_keys.add(fields[4])
                    try:
                        mass = float(fields[1])
                    except ValueError:
                        counts["missing_mass"] += 1
                        continue
                    # Allow extra rounding headroom before checking the exact RDKit mass.
                    eps = max(0.002, mass * 12e-6)
                    i, j = bisect_left(masses, mass - eps), bisect_right(masses, mass + eps)
                    if i == j:
                        continue
                    counts["in_any_prefilter"] += 1
                    structure = Chem.MolFromInchi(fields[2].decode("ascii"))
                    if structure is None:
                        counts["invalid_molecule"] += 1
                        continue
                    score_key = metric_key(Chem.MolToSmiles(structure, isomericSmiles=True))
                    if not score_key:
                        counts["invalid_metric_key"] += 1
                        continue
                    exact_mass = rdMolDescriptors.CalcExactMolWt(structure)
                    for query_index in range(i, j):
                        ppm = (exact_mass / masses[query_index] - 1) * 1e6
                        if abs(ppm) > 10:
                            continue
                        qid = sorted_queries[query_index]
                        found[qid].add(score_key)
                        if score_key == labels[qid]:
                            exact[qid].add((member, fields[4].decode("ascii"), fields[8].decode("ascii"),
                                            fields[11].decode("ascii"), ppm))
            receipts[member] = {"counts": dict(counts), "sha256": digest.hexdigest(),
                                 "zip_crc32": f"{member_info.CRC:08x}", "compressed_size": member_info.compress_size}
            print(member, receipts[member], flush=True)
    details, summary = [], defaultdict(Counter)
    for (panel, query), mass in queries.items():
        qid = (panel, query)
        details.append({"panel": panel, "query": query, "neutral_mass": mass,
                        "unique_candidates_10ppm": len(found[qid]), "exact_matches": sorted(exact[qid])})
        summary[panel].update({"total": 1, "with_cands": bool(found[qid]), "exact": bool(exact[qid])})
    return {"source": URL, "source_zip_bytes": ZIP_LENGTH, "tables": receipts,
            "unique_parented_product_full_keys": len(raw_keys - {b""}), "summary": summary, "queries": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-repo", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.historical_repo / "tools"))
    from metric_key import metric_key

    RDLogger.DisableLog("rdApp.*")
    queries, labels = build_queries(metric_key)
    results = audit(queries, labels, metric_key)
    (FILES / "hexpmetdb_mass_coverage.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(results["unique_parented_product_full_keys"], dict(results["summary"]), flush=True)


if __name__ == "__main__":
    main()
