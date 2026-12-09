"""Measure blind spectral and taxonomic coverage in processed PF1600 extracts."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from io import BufferedReader, RawIOBase, StringIO
import json
from pathlib import Path
import random
import re
import tarfile

import numpy as np
import pyarrow.parquet as pq


ADDUCTS = {"[M+H]+": "+", "[M-H]-": "-"}
MASS_PPM = 1e-5
FRAGMENT_DA = 0.02
MIN_MATCHED = 6
MIN_SCORE = 0.80


@dataclass(frozen=True)
class Query:
    panel: str
    mid: str
    spectrum_id: str
    adduct: str
    precursor: float
    mz: np.ndarray
    weight: np.ndarray


class PartStream(RawIOBase):
    """Read a fixed contiguous snapshot of complete archive ranges without copying."""

    def __init__(self, directory, maximum=None):
        super().__init__()
        self.segments = []
        self.active = None
        self.length = 0
        for start, end, path in sorted(self.parts(directory)):
            if start != self.length or path.stat().st_size != end - start + 1:
                break
            if maximum is not None and end + 1 > maximum:
                break
            self.segments.append(path)
            self.length = end + 1
        self.remaining = iter(self.segments)

    @staticmethod
    def parts(directory):
        for path in directory.glob("*.part"):
            names = path.stem.split("-")
            if len(names) == 2 and all(name.isdigit() for name in names):
                yield int(names[0]), int(names[1]), path

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.closed:
            raise ValueError("Archive range stream is closed")
        while True:
            if self.active is None:
                path = next(self.remaining, None)
                if path is None:
                    return 0
                self.active = path.open("rb")
            n = self.active.readinto(buffer)
            if n:
                return n
            self.active.close()
            self.active = None

    def close(self):
        if self.active is not None:
            self.active.close()
        super().close()


def peaks(mz, intensity, precursor):
    mz, intensity = np.asarray(mz), np.asarray(intensity)
    valid = (np.isfinite(mz) & np.isfinite(intensity) & (mz >= 45)
             & (mz < precursor - 0.05) & (intensity > 0))
    mz, intensity = mz[valid], intensity[valid]
    if not len(mz):
        return mz, intensity
    intensity = intensity / intensity.max()
    order = np.argsort(-intensity, kind="stable")[:64]
    order = order[intensity[order] >= 0.003]
    order = order[np.argsort(mz[order])]
    weight = np.sqrt(intensity[order])
    return mz[order], weight / np.linalg.norm(weight)


def panel_queries(panels):
    totals = defaultdict(set)
    by_polarity = defaultdict(list)
    fields = ["molecule_id", "spectrum_id", "adduct", "precursor_mz",
              "ms2_mzs", "ms2_normalized_intensities"]
    for name, path in panels.items():
        for row in pq.read_table(path, columns=fields).to_pylist():
            mid = row["molecule_id"]
            totals[name].add(mid)
            adduct, precursor = row["adduct"], row["precursor_mz"]
            if adduct not in ADDUCTS or not precursor or not np.isfinite(precursor) or precursor <= 0:
                continue
            mz, weight = peaks(row["ms2_mzs"], row["ms2_normalized_intensities"], precursor)
            by_polarity[ADDUCTS[adduct]].append(Query(name, mid, row["spectrum_id"], adduct,
                                                       precursor, mz, weight))
    index = {}
    for polarity, queries in by_polarity.items():
        queries.sort(key=lambda q: q.precursor)
        index[polarity] = (np.asarray([q.precursor for q in queries]), queries)
    return totals, index


def match(query, mz, weight):
    qi, ri = np.where(abs(query.mz[:, None] - mz) <= FRAGMENT_DA)
    if len(qi) < MIN_MATCHED:
        return 0.0, 0
    values = query.weight[qi] * weight[ri]
    q_used, r_used = set(), set()
    cosine = 0.0
    for idx in np.argsort(-values, kind="stable"):
        q, r = qi[idx], ri[idx]
        if q not in q_used and r not in r_used:
            q_used.add(q)
            r_used.add(r)
            cosine += values[idx]
    return min(float(cosine), 1.0), len(q_used)


def bounds(index, precursor, polarity):
    masses, queries = index.get(polarity, ([], []))
    lo = np.searchsorted(masses, precursor / (1 + MASS_PPM), side="left")
    hi = np.searchsorted(masses, precursor / (1 - MASS_PPM), side="right")
    return queries[lo:hi]


def observed_adduct(header):
    for field in ("ADDUCT", "ION", "IONTYPE", "PRECURSORTYPE"):
        value = header.get(field)
        if value:
            return value.replace(" ", "")
    return None


def mgf_spectra(stream, polarity, index, counts):
    header, mz, weights = {}, [], []
    found = []
    for raw in stream:
        line = raw.decode("utf-8", errors="replace").strip()
        if line == "BEGIN IONS":
            header, mz, weights, found = {}, [], [], []
        elif line == "END IONS":
            counts["mgf_spectra"] += 1
            adduct = observed_adduct(header)
            if adduct is not None:
                counts["mgf_spectra_with_adduct"] += 1
                counts["observed_adduct_" + adduct] += 1
            if not found:
                continue
            charge = header.get("CHARGE", "").strip()
            if charge and charge not in ("1+", "1-", "+1", "-1", "1"):
                continue
            expected_charge = "1+" if polarity == "+" else "1-"
            if charge not in ("", "1", expected_charge, expected_charge[::-1]):
                continue
            if adduct is not None and adduct not in ADDUCTS:
                continue
            prec = float(header["PEPMASS"].split()[0])
            yield header, adduct, prec, found, *peaks(mz, weights, prec)
        elif "=" in line:
            key, value = line.split("=", 1)
            header[key.upper()] = value
            if key.upper() == "PEPMASS":
                try:
                    precursor = float(value.split()[0])
                    found = (True,) if index is None and np.isfinite(precursor) and precursor > 0 else (
                        bounds(index, precursor, polarity) if index is not None else ()
                    )
                except (ValueError, IndexError):
                    found = []
        elif found and line and (line[0].isdigit() or line[0] == "."):
            values = line.split()
            if len(values) >= 2:
                try:
                    mz.append(float(values[0]))
                    weights.append(float(values[1]))
                except ValueError:
                    pass


def sample_id(path):
    match_id = re.search(r"VGF\d+_[A-H]\d+", path, flags=re.I)
    return match_id.group(0).upper() if match_id else None


def matched_features(stream, sample, polarity, index, counts, mass_sets, hits):
    for head, adduct, precursor, nearby, mz, weight in mgf_spectra(stream, polarity, index, counts):
        key = signature(polarity, precursor, mz, weight)
        for query in nearby:
            if adduct is not None and adduct != query.adduct:
                continue
            unit = (query.panel, query.mid)
            mass_sets["mass"][sample].add(unit)
            if adduct is not None:
                mass_sets["confirmed_mass"][sample].add(unit)
            if len(query.mz) < MIN_MATCHED or len(mz) < MIN_MATCHED:
                continue
            cosine, n = match(query, mz, weight)
            if n < MIN_MATCHED or cosine < MIN_SCORE:
                continue
            row = dict(sample=sample, query_spectrum=query.spectrum_id, precursor=precursor, adduct=adduct,
                       cosine=round(cosine, 8), n=n, signature=key,
                       reference_scan=head.get("SCANS", head.get("TITLE", "")))
            identity = (sample, key, adduct is not None)
            if identity not in hits[unit] or hits[unit][identity]["cosine"] < cosine:
                hits[unit][identity] = row


def signature(polarity, precursor, mz, weight):
    return hashlib.sha256(f"{polarity}:{precursor:.4f}".encode() + mz.round(3).tobytes()
                          + weight.round(3).tobytes()).hexdigest()[:20]


def genescore(rows, sample_genus, confirmed):
    retained = {}
    for row in rows:
        sample = row["sample"]
        if sample not in sample_genus or (confirmed and row["adduct"] is None):
            continue
        if sample not in retained or (row["cosine"], row["signature"]) > (
                retained[sample]["cosine"], retained[sample]["signature"]):
            retained[sample] = row
    fingerprints = defaultdict(dict)
    for row in retained.values():
        genus = sample_genus[row["sample"]]
        co = row["cosine"]
        fingerprints[row["signature"]][genus] = max(co, fingerprints[row["signature"]].get(genus, 0))
    vote = Counter()
    supports = Counter(sample_genus[sample] for sample in retained)
    for gene_scores in fingerprints.values():
        for genus, cosine in gene_scores.items():
            vote[genus] += cosine / len(gene_scores)
    ordered = sorted(vote.items(), key=lambda pair: (-pair[1], pair[0]))
    if not ordered:
        return {"genus": None, "votes": [], "extracts": 0, "unique_spectra": 0}
    leader, lead = ordered[0]
    total = sum(vote.values())
    independent = sum(leader in group for group in fingerprints.values())
    accepted = supports[leader] >= 2 and independent >= 2 and lead > (total - lead)
    return {"genus": leader if accepted else None, "votes": ordered, "extracts": len(retained),
            "unique_spectra": len(fingerprints), "leader_extracts": supports[leader],
            "leader_unique_spectra": independent}


def parse_taxa(tax_files, sample_files):
    genus = {}
    family = {}
    extracts = {}
    for sample, payload in sample_files.items():
        rows = csv.DictReader(StringIO(payload.decode("utf-8-sig", errors="replace")), delimiter="\t")
        for row in rows:
            if row.get("sample_id") == sample and row.get("sample_type", "").lower() == "sample":
                extracts[sample] = row.get("sample_substance_name") or sample
    for sample, lines in tax_files.items():
        if sample not in extracts:
            continue
        values = set()
        families = set()
        for payload in lines:
            text = payload.decode("utf-8-sig", errors="replace")
            for row in csv.DictReader(StringIO(text), delimiter="\t"):
                if row.get("is_approximate_match", "").lower() == "true":
                    continue
                reported = row.get("query_otol_genus", "")
                if row.get("sample_id") == sample and re.fullmatch(r"[A-Z][a-z-]+", reported):
                    values.add(reported)
                    parent = row.get("query_otol_family", "")
                    if re.fullmatch(r"[A-Z][a-z-]+", parent):
                        families.add(parent)
        if len(values) == 1:
            genus[sample] = values.pop()
            if len(families) == 1:
                family[sample] = families.pop()
    return extracts, genus, family


def run(panels, archive, out, max_members=None, checkpoint_mib=None):
    totals, index = panel_queries(panels)
    counts, mass_sets, hits = Counter(), defaultdict(lambda: defaultdict(set)), defaultdict(dict)
    spectral_counts = defaultdict(Counter)
    samples = defaultdict(set)
    tax_files = defaultdict(list)
    sample_files = {}
    archive_complete = True
    if archive.is_dir():
        maximum = None if checkpoint_mib is None else checkpoint_mib * 1024 * 1024
        parts = PartStream(archive, maximum)
        bytes_available = parts.length
        source = BufferedReader(parts)
    else:
        bytes_available = archive.stat().st_size
        source = archive.open("rb")
    with source, tarfile.open(fileobj=source, mode="r|gz") as tar:
        try:
            for member in tar:
                counts["members"] += 1
                if max_members and counts["members"] > max_members:
                    archive_complete = False
                    break
                name = member.name
                sample = sample_id(name)
                if not member.isfile() or not sample:
                    continue
                if name.lower().endswith("_taxo_metadata.tsv"):
                    tax_files[sample].append(tar.extractfile(member).read())
                elif Path(name).name.casefold() == f"{sample}_metadata.tsv".casefold():
                    sample_files[sample] = tar.extractfile(member).read()
                mode = re.search(r"_features_ms2_(pos|neg)\.mgf$", name, re.I)
                if mode:
                    polarity = "+" if mode[1].lower() == "pos" else "-"
                    matched_features(tar.extractfile(member), sample, polarity, index,
                                     spectral_counts[sample], mass_sets, hits)
                    samples[sample].add(polarity)
        except (EOFError, tarfile.ReadError) as error:
            archive_complete = False
            print(f"Partial archive ended: {error}", flush=True)
    material_ids, sample_genus, sample_family = parse_taxa(tax_files, sample_files)
    extracts = set(material_ids).intersection(samples)
    material_genera = defaultdict(set)
    for sample, genus in sample_genus.items():
        if sample in extracts:
            material_genera[material_ids[sample]].add(genus)
    common = {material: values.pop() for material, values in material_genera.items() if len(values) == 1}
    accepted_mass = {kind: {unit for sample in extracts for unit in mass_sets[kind][sample]}
                     for kind in ("mass", "confirmed_mass")}
    population = sum((spectral_counts[x] for x in samples), Counter())
    qualified = sum((spectral_counts[x] for x in extracts), Counter())
    counts.update(population)
    counts["mgf_spectra_from_extracts"] = qualified["mgf_spectra"]
    counts["mgf_spectra_from_extracts_with_adduct"] = qualified["mgf_spectra_with_adduct"]
    report = {"archive": str(archive), "archive_bytes": bytes_available, "archive_complete": archive_complete,
              "panel_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in panels.items()},
              "extracts": len(extracts), "extract_polarities": Counter(mode for s in extracts for mode in samples[s]),
              "independent_extractions": len({material_ids[s] for s in extracts}),
              "extracts_with_genus": len(common), "genera": len(set(common.values())),
              "families": len({sample_family[s] for s in extracts if s in sample_family}),
              "counts": counts, "panels": {}}
    restricted_hits = {unit: [dict(row, sample=material_ids[row["sample"]], sample_file=row["sample"])
                              for row in result.values() if row["sample"] in extracts]
                       for unit, result in hits.items()}
    summarize(totals, index, restricted_hits, common, accepted_mass, report, out)


def summarize(totals, index, hits, common, accepted_mass, report, out, protocol_sha256=None):
    order = sorted(common)
    permuted = [common[sample] for sample in order]
    random.Random(20261207).shuffle(permuted)
    shuffled = dict(zip(order, permuted))
    frequencies = Counter(common.values())
    if Counter(permuted) != frequencies:
        raise RuntimeError("Shuffled genera must preserve extract frequencies")
    report["genus_frequency_by_extract"] = dict(sorted(frequencies.items()))
    report["random_pair_shared_genus"] = (
        sum(n * (n - 1) for n in frequencies.values()) / (len(order) * (len(order) - 1))
        if len(order) >= 2 else None
    )
    # A supplementary null with complete permutations of the same extract labels.
    null_rng = random.Random(20261208)
    reusable = {
        unit: evidence for unit, evidence in hits.items()
        if len({row["sample"] for row in evidence if row["sample"] in common}) >= 2
        and len({row["signature"] for row in evidence if row["sample"] in common}) >= 2
    }
    permuted_counts = {panel: [] for panel in totals}
    for _ in range(256):
        permuted = [common[sample] for sample in order]
        null_rng.shuffle(permuted)
        null = dict(zip(order, permuted))
        accepted_units = Counter(unit[0] for unit, evidence in reusable.items()
                                 if genescore(evidence, null, False)["genus"])
        for panel in totals:
            permuted_counts[panel].append(accepted_units[panel])
    out.mkdir(exist_ok=True, parents=True)
    with (out / "coverage.jsonl").open("w", encoding="utf-8") as detail:
        for panel, ids in totals.items():
            coverage = Counter()
            coverage["queries"] = len(ids)
            supported = {q.mid for _, qs in index.values() for q in qs if q.panel == panel}
            enough_peaks = {q.mid for _, qs in index.values() for q in qs
                            if q.panel == panel and len(q.mz) >= MIN_MATCHED}
            coverage["query_adduct_supported"] = len(supported)
            coverage["query_adduct_and_peaks_supported"] = len(enough_peaks)
            for mid in sorted(ids):
                unit = (panel, mid)
                matched = hits.get(unit, [])
                actual = genescore(matched, common, True)
                decoy = genescore(matched, shuffled, True)
                anchored = genescore(matched, common, False)
                anchored_shuffled = genescore(matched, shuffled, False)
                coverage["mass"] += unit in accepted_mass["mass"]
                coverage["confirmed_mass"] += unit in accepted_mass["confirmed_mass"]
                coverage["spectral_match"] += bool(matched)
                coverage["spectral_match_confirmed"] += any(row["adduct"] for row in matched)
                coverage["genus"] += bool(actual["genus"])
                coverage["shuffled_genus"] += bool(decoy["genus"])
                coverage["anchored_genus"] += bool(anchored["genus"])
                coverage["anchored_shuffled_genus"] += bool(anchored_shuffled["genus"])
                coverage["single_extract_match"] += anchored["extracts"] == 1
                coverage["single_fingerprint_match"] += anchored["unique_spectra"] == 1
                detail.write(json.dumps(dict(panel=panel, molecule_id=mid, matches=matched,
                                             genus=actual, shuffled=decoy, anchored=anchored,
                                             anchored_shuffled=anchored_shuffled,
                                             mass=unit in accepted_mass["mass"],
                                             confirmed_mass=unit in accepted_mass["confirmed_mass"])) + "\n")
            report["panels"][panel] = coverage
    report["anchor_permutation_null"] = {}
    for panel, values in permuted_counts.items():
        observed = report["panels"][panel]["anchored_genus"]
        report["anchor_permutation_null"][panel] = {
            "permutations": len(values), "observed_anchors": observed, "mean_anchors": sum(values)/len(values),
            "null_histogram": dict(sorted(Counter(values).items())),
            "fraction_at_least_observed_with_plus_one": (1 + sum(v >= observed for v in values)) / (1 + len(values)),
        }
    report["coverage_sha256"] = hashlib.sha256((out / "coverage.jsonl").read_bytes()).hexdigest()
    report["protocol_sha256"] = protocol_sha256 or hashlib.sha256(
        Path(__file__).with_name("PROTOCOL.md").read_bytes()).hexdigest()
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", action="append", required=True, metavar="NAME=PARQUET")
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-members", type=int)
    parser.add_argument("--checkpoint-mib", type=int)
    args = parser.parse_args()
    args_map = {name: Path(path) for name, path in (item.split("=", 1) for item in args.queries)}
    run(args_map, args.archive, args.out, args.max_members, args.checkpoint_mib)
