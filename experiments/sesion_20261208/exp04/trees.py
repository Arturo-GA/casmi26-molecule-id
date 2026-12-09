"""Extract experimental MS²–MS³ branches from checksummed MSnLib v8 files."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "external"))
from check_train_overlap import metric_key

DATA = HERE / "data"
URL = "https://zenodo.org/records/21105617/files"
INPUTS = {
    "20241003_nihnp_neg_msn.mgf": "5efe6a20725fa6f8d5940e73e5a8c05a",
    "20241003_nihnp_pos_msn.mgf": "225e72c9a70489a279762f20448cbfc2",
    "20250828_targetmol_hts_np_neg_msn.mgf": "2891f986185c202756de454f3d1d4cb4",
    "20250828_targetmol_hts_np_pos_msn.mgf": "954ff7dba644b12954724bc3d7be029d",
}
ADDUCTS = {"[M+H]+", "[M-H]-"}
SINGLE = {"", "SINGLE_BEST_SCAN", "SINGLE_SCAN"}


def digest(file, algorithm="sha256"):
    with file.open("rb") as handle:
        return file_digest(handle, algorithm).hexdigest()


def candidates(path):
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if line == "BEGIN IONS":
                metadata, peaks = {}, []
                enabled = None
            elif line == "END IONS":
                if enabled:
                    yield metadata, peaks
            elif "=" in line:
                key, _, value = line.partition("=")
                metadata[key.upper()] = value
            elif line and line[0].isdigit():
                if enabled is None:
                    enabled = (metadata.get("MSLEVEL") in {"2", "3"}
                               and metadata.get("SPECTYPE", "") in SINGLE
                               and metadata.get("ADDUCT") in ADDUCTS
                               and metadata.get("QUALITY_CHIMERIC", "PASSED") == "PASSED")
                if enabled:
                    mass, intensity = map(float, line.split()[:2])
                    if isfinite(mass) and isfinite(intensity) and mass > 0 and intensity > 0:
                        peaks.append((mass, intensity))


def peak_arrays(peaks, precursor):
    return [[m, intensity] for m, intensity in sorted(peaks) if m < precursor - 1.5]


def energy_chain(value):
    parsed = json.loads(value)
    while isinstance(parsed, list) and len(parsed) == 1:
        parsed = parsed[0]
    return parsed if isinstance(parsed, list) else [parsed]


@lru_cache(maxsize=None)
def structure(smiles):
    return metric_key(smiles)


def read_features(path):
    features = defaultdict(lambda: dict(roots=[], children=[]))
    counts = Counter()
    for metadata, peaks in candidates(path):
        accession = metadata.get("SCANS", "")
        feature = metadata.get("FEATURELIST_FEATURE_ID") or metadata.get("FEATURE_ID")
        if not accession.isdigit() or not feature:
            counts["missing_single_scan_accession"] += 1
            continue
        origin = feature, metadata.get("SMILES", ""), metadata["ADDUCT"]
        precursor = float(metadata["PEPMASS"].split()[0])
        if metadata["MSLEVEL"] == "2":
            peaks = peak_arrays(peaks, precursor)
            energies = energy_chain(metadata["COLLISION_ENERGY"])
            if len(peaks) >= 2 and len(energies) == 1:
                features[origin]["roots"].append((int(accession), precursor, energies[0], peaks,
                                                   metadata.get("FORMULA")))
                counts["observed_ms2_single_scans"] += 1
        else:
            ion_chain = json.loads(metadata.get("MSN_PRECURSOR_MZS", "[]"))
            energies = energy_chain(metadata.get("MSN_COLLISION_ENERGIES", "[]"))
            if len(ion_chain) != 2 or len(energies) != 2:
                counts["missing_ms3_chain"] += 1
                continue
            peaks = peak_arrays(peaks, ion_chain[1])
            if len(peaks) >= 2:
                features[origin]["children"].append((int(accession), *ion_chain, *energies, peaks))
                counts["observed_ms3_single_scans"] += 1
    for (feature, smiles, adduct), group in sorted(features.items()):
        key = structure(smiles)
        if not key:
            counts["feature_without_valid_structure"] += 1
            continue
        for accession, precursor, energy, root_peaks, formula in group["roots"]:
            branch = {}
            for child_scan, root, parent, root_energy, child_energy, child_peaks in group["children"]:
                if (abs(root - precursor) > max(0.006, precursor * 10e-6) or abs(root_energy - energy) > 1e-4
                        or not any(abs(mass - parent) <= 0.01 for mass, _ in root_peaks)):
                    continue
                # The acquisition precursor is the branch ID. Aligned repeated acquisitions use the same m/z.
                index = round(parent, 3)
                order = abs(child_energy - 40), child_scan
                if index not in branch or order < branch[index][0]:
                    branch[index] = order, dict(parent=parent, child_scan=child_scan,
                                                collision_energy=child_energy, peaks=child_peaks)
            if not branch:
                continue
            counts["usable_root_scans"] += 1
            counts["usable_branches"] += len(branch)
            yield dict(key=key, formula=formula, adduct=adduct, precursor=precursor, feature_id=feature,
                       root_scan=accession, root_energy=energy, root_peaks=root_peaks,
                       branches=[branch[b][1] for b in sorted(branch)], source=path.name), counts
    yield None, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA / "trees.jsonl")
    parser.add_argument("inputs", nargs="*", choices=tuple(INPUTS))
    args = parser.parse_args()
    files = {}
    trees = args.output
    temporary = trees.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for name in args.inputs or INPUTS:
            md5 = INPUTS[name]
            path = DATA / name
            if digest(path, "md5") != md5:
                raise ValueError(f"Checksum mismatch {name}")
            for row, stats in read_features(path):
                if row is not None:
                    handle.write(json.dumps(row, separators=(",", ":")) + "\n")
            files[name] = dict(url=f"{URL}/{name}?download=1", md5=md5, sha256=digest(path), counts=dict(stats))
            print(name, dict(stats), flush=True)
    temporary.replace(trees)
    report = dict(inputs=files, trees_sha256=digest(trees), path=trees.name)
    trees.with_suffix(".manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
