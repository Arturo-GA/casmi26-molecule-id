"""Run the blind conjugate retriever on one or more CASMI-spectrum parquets."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors

from chemistry import H, PROTON, WATER, blocks, component_fragments, formula_mass, products, read_parent
from spectra import OFFSETS, PPM, close_indices, read_queries, read_train, reverse_match


ARMS = ("dual", "shuffled_b")
GATES = ("mass_pairs", "with_b_references", "parent_spectral_pairs", "parent_spectral_with_b",
         "dual_spectral_pairs", "examined_pairs", "valid_products", "residual_products")
SIMPLE_LOSSES = (WATER, WATER * 2, formula_mass("NH3"), formula_mass("CO"), formula_mass("CO2"))
TOP_PAIRS_PER_VIEW = 16


def shuffled_blocks(all_blocks, refs):
    shifted = {}
    for family in {block.family for block in all_blocks}:
        for polarity in ("+", "-"):
            bank = {}
            for block in all_blocks:
                if block.family == family and refs.get((block.key, polarity)):
                    bank.setdefault(block.key, block)
            eligible = sorted(bank.values(), key=lambda b: (b.mass, b.key))
            while len(eligible) > 1:
                n = 3 if len(eligible) == 3 else 2
                group, eligible = eligible[:n], eligible[n:]
                for origin, replacement in zip(group, group[1:] + group[:1]):
                    shifted[(origin.key, polarity, family)] = replacement
    return shifted


def best_parent_references(query, low, high, mass_index, parent_refs, match_cache, found):
    start = np.searchsorted(mass_index, low, side="left")
    stop = np.searchsorted(mass_index, high, side="right")
    best = {}
    for ref in parent_refs[start:stop]:
        key = (ref.key, ref.smiles)
        found.add(key)
        cached = match_cache.get(ref.spectrum.sid)
        if cached is None:
            cached = match_cache[ref.spectrum.sid] = reverse_match(query, ref.spectrum)
        score, matched = cached
        if len(matched) >= 2 and score >= 0.45:
            proposal = (score, len(matched), ref, matched)
            if key not in best or proposal[:2] > best[key][:2]:
                best[key] = proposal
    return best


def carrier_offsets(query):
    protonation = PROTON if query.polarity == "+" else -PROTON
    offset = OFFSETS[query.adduct]
    if query.adduct in ("[M-H2O+H]+", "[M-H2O-H]-", "[M-2H2O+H]+"):
        return (protonation,)
    return tuple(sorted({protonation, offset}))


def best_block_reference(query, references, banned, has_loss):
    best_score = 0.0
    best_peaks = frozenset()
    best_id = None
    for reference in references:
        score, matched = reverse_match(query, reference, banned)
        if score >= 0.45 and (len(matched) >= 2 or (matched and has_loss)):
            if (score, len(matched)) > (best_score, len(best_peaks)):
                best_score, best_peaks, best_id = score, matched, reference.sid
    return best_score, best_peaks, best_id


def ion_masses(neutrals, carriers):
    offsets = [carrier + shift * H for carrier in carriers for shift in (-1, 0, 1)]
    return (neutrals[:, None] + np.asarray(offsets)).reshape(-1)


@lru_cache(maxsize=4096)
def free_masses(smiles):
    mol = read_parent(smiles)
    return np.concatenate((component_fragments(mol), np.array([Descriptors.ExactMolWt(mol)])))


@lru_cache(maxsize=4096)
def valid_products(parent_smiles, block):
    parent = read_parent(parent_smiles)
    if parent is None or parent.GetNumHeavyAtoms() > 70:
        return []
    return list(products(parent, block))


@lru_cache(maxsize=2048)
def product_fragments(smiles, mol, endpoints):
    return component_fragments(mol, endpoints)


def structure_candidates(query, pair):
    a, b = pair["a"], pair["b"]
    carriers = carrier_offsets(query)
    eligible = []
    for smiles, product, endpoints in valid_products(a.smiles, b):
        exact = Descriptors.ExactMolWt(product)
        ppm = 1e6 * (exact - query.mass) / query.mass
        if abs(ppm) <= 1e6 * PPM:
            eligible.append((smiles, product, endpoints, exact, ppm))
    if not eligible:
        return eligible, []
    free = np.concatenate((free_masses(a.smiles), free_masses(b.smiles)))
    without_link = close_indices(query.mz, ion_masses(free, carriers))
    unavailable = pair["a_peaks"] | pair["b_peaks"] | without_link
    ranked = []
    for smiles, product, endpoints, exact, ppm in eligible:
        loss = [exact + carrier - loss for carrier in carriers for loss in SIMPLE_LOSSES]
        banned = unavailable | close_indices(query.mz, loss)
        link_masses = product_fragments(smiles, product, endpoints)
        additional = close_indices(query.mz, ion_masses(link_masses, carriers)) - banned
        if not additional:
            continue
        additional = sorted(additional)
        residual = float(query.weight[additional].sum() / query.weight.sum())
        ranked.append(dict(smiles=smiles, key=Chem.MolToInchiKey(product)[:14],
                           ppm=round(ppm, 6), residual=round(residual, 8),
                           additional_mz=query.mz[additional].round(6).tolist(),
                           score=round(pair["a_score"] + pair["b_score"] + residual, 8)))
    return eligible, ranked


def find_pairs(query, search_blocks, index, b_refs, shifted, gates):
    arm_pairs = {arm: [] for arm in ARMS}
    mass_index, parents = index.get(query.polarity, (np.array([]), []))
    matches = {}
    for block in search_blocks:
        target = query.mass - block.mass + WATER
        width = query.mass * PPM
        mass_found = set()
        best_parents = best_parent_references(query, target - width, target + width,
                                              mass_index, parents, matches, mass_found)
        direct = b_refs.get((block.key, query.polarity), ())
        replacement = shifted.get((block.key, query.polarity, block.family))
        negative = b_refs.get((replacement.key, query.polarity), ()) if replacement else ()
        for arm, refs in zip(ARMS, (direct, negative)):
            audit = gates[arm]
            audit["mass_pairs"] += len(mass_found)
            audit["parent_spectral_pairs"] += len(best_parents)
            if not refs:
                continue
            audit["with_b_references"] += len(mass_found)
            audit["parent_spectral_with_b"] += len(best_parents)
            for a_score, _, a, a_peaks in best_parents.values():
                loss = close_indices(query.mz, np.array([a.mass + c for c in carrier_offsets(query)]))
                b_score, b_peaks, b_id = best_block_reference(query, refs, a_peaks, bool(loss - a_peaks))
                if not b_peaks:
                    continue
                audit["dual_spectral_pairs"] += 1
                arm_pairs[arm].append(dict(a=a, b=block, a_score=a_score, b_score=b_score,
                                           a_peaks=a_peaks, b_peaks=b_peaks, b_sid=b_id,
                                           control_b=replacement.name if arm == "shuffled_b" else None))
    return arm_pairs


def recover(views, search_blocks, index, b_refs, shifted):
    gates = {arm: Counter({key: 0 for key in GATES}) for arm in ARMS}
    options = {arm: {} for arm in ARMS}
    connectivity_groups = {arm: defaultdict(set) for arm in ARMS}
    for query in views:
        pairs = find_pairs(query, search_blocks, index, b_refs, shifted, gates)
        for arm, feasible in pairs.items():
            feasible.sort(key=lambda p: (-p["a_score"] - p["b_score"],
                                         p["a"].key, p["a"].smiles, p["b"].name))
            gates[arm]["examined_pairs"] += min(TOP_PAIRS_PER_VIEW, len(feasible))
            for pair in feasible[:TOP_PAIRS_PER_VIEW]:
                eligible, ranked = structure_candidates(query, pair)
                gates[arm]["valid_products"] += len(eligible)
                gates[arm]["residual_products"] += len(ranked)
                group = (pair["a"].key, pair["b"].key, pair["b"].family)
                connectivity_groups[arm][group].update(
                    Chem.MolToInchiKey(mol)[:14] for _, mol, _, _, _ in eligible
                )
                for candidate in ranked:
                    smiles = candidate["smiles"]
                    old = options[arm].get(smiles)
                    if old is not None and old["score"] >= candidate["score"]:
                        continue
                    options[arm][smiles] = dict(
                        candidate, _group=group, family=pair["b"].family, component_b=pair["b"].name,
                        component_b_key=pair["b"].key, component_a_key=pair["a"].key,
                        component_a_smiles=pair["a"].smiles,
                        component_a_score=round(pair["a_score"], 8), component_b_score=round(pair["b_score"], 8),
                        a_mz=query.mz[sorted(pair["a_peaks"])].round(6).tolist(),
                        b_mz=query.mz[sorted(pair["b_peaks"])].round(6).tolist(),
                        donor_b=pair["control_b"], query_spectrum=query.sid,
                        train_a_spectrum=pair["a"].spectrum.sid, train_b_spectrum=pair["b_sid"],
                    )
    return {arm: finish_arm(views, gates[arm], options[arm], connectivity_groups[arm]) for arm in ARMS}


def finish_arm(views, gates, options, groups):
    ranked = sorted(options.values(), key=lambda c: (-c["score"], c["key"], c["smiles"]))
    if ranked:
        status = "candidate_hypotheses"
    elif not views:
        status = "unsupported_or_empty_views"
    else:
        status = {
            "mass_pairs": "no_train_mass_pair",
            "with_b_references": "no_b_reference",
            "parent_spectral_pairs": "no_parent_spectral_support",
            "parent_spectral_with_b": "no_b_reference_on_parent_supported_pairs",
            "dual_spectral_pairs": "no_independent_b_support",
            "valid_products": "no_compatible_link",
            "residual_products": "no_link_retaining_residual_peak",
        }
        status = next(value for gate, value in status.items() if not gates[gate])
    previous = None
    rank = 0
    for position, candidate in enumerate(ranked, 1):
        if candidate["score"] != previous:
            rank = position
            previous = candidate["score"]
        candidate["rank"] = rank
        candidate["link_status"] = ("site_unresolved" if len(groups[candidate.pop("_group")]) > 1
                                    else "single_enumerated_connectivity")
    return dict(status=status, gates=gates, distinct_products=len(ranked),
                distinct_connectivities=len({c["key"] for c in ranked}), candidates=ranked)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(2 ** 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_mask(paths):
    masked = set()
    for path in paths:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            entry = line.strip().upper()
            if not entry:
                continue
            if not re.fullmatch(r"[A-Z]{14}(?:-[A-Z]{10}-[A-Z])?", entry):
                raise ValueError(f"Expected one InChIKey per line in {path}: {entry!r}")
            masked.add(entry[:14])
    return masked


def save_run(name, path, groups, search_blocks, index, refs, shifted, out, summary):
    out.mkdir(parents=True, exist_ok=True)
    paths = dict(predictions=out / "predictions.jsonl", candidates=out / "candidates.csv")
    fields = ["molecule_id", "rank", "smiles", "arm", "key", "family", "score", "link_status",
              "component_a_score", "component_b_score", "residual", "component_b", "donor_b"]
    status = {arm: Counter() for arm in ARMS}
    totals = {arm: Counter() for arm in ARMS}
    with paths["predictions"].open("w", encoding="utf-8", newline="\n") as detail, \
            paths["candidates"].open("w", encoding="utf-8", newline="") as tabular:
        table = csv.DictWriter(tabular, fieldnames=fields)
        table.writeheader()
        for i, (molecule_id, views) in enumerate(groups.items(), 1):
            arms = recover(views, search_blocks, index, refs, shifted)
            for arm, result in arms.items():
                status[arm][result["status"]] += 1
                totals[arm].update(result["gates"])
                for candidate in result["candidates"]:
                    if candidate["rank"] <= 25:
                        row = dict(candidate, molecule_id=molecule_id, arm=arm)
                        table.writerow({field: row[field] for field in fields})
            detail.write(json.dumps(dict(molecule_id=molecule_id, supported_views=len(views), arms=arms)) + "\n")
            if i % 50 == 0 or i == len(groups):
                print(f"{name}: {i}/{len(groups)} molecules", flush=True)
    report = dict(summary, panel=name, panel_sha256=sha256(path), queries=len(groups),
                  statuses=status, gate_totals=totals, output_sha256={k: sha256(v) for k, v in paths.items()})
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--queries", action="append", required=True, help="Parquet path or name=parquet; repeatable")
    parser.add_argument("--mask-keys", type=Path, action="append", default=[])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.warning")
    started = time.perf_counter()
    all_blocks = blocks()
    search_blocks = [block for block in all_blocks if not block.name.endswith("-control")]
    panels = {}
    for specification in args.queries:
        if "=" in specification:
            name, location = specification.split("=", 1)
        else:
            location, name = specification, Path(specification).stem
        path = Path(location)
        if not re.fullmatch(r"[\w.-]+", name) or name in panels or name in (".", ".."):
            parser.error(f"Invalid or duplicate panel name: {name}")
        panels[name] = (path, read_queries(path))
    masses = np.unique([view.mass - block.mass + WATER
                        for _, groups in panels.values() for views in groups.values()
                        for view in views if view.mass > 0 for block in search_blocks])
    masked = read_mask(args.mask_keys)
    if len(masses):
        index, refs = read_train(args.train, masses, {b.key for b in all_blocks}, masked)
    else:
        index, refs = {}, {}
    shifted = shuffled_blocks(all_blocks, refs)
    provenance = {
        "train_path": str(args.train.resolve()), "train_size": args.train.stat().st_size,
        "train_sha256": sha256(args.train),
        "mask_sha256": {str(path): sha256(path) for path in args.mask_keys}, "masked_connectivities": len(masked),
        "script_sha256": {module: sha256(Path(__file__).with_name(module))
                          for module in ("retrieve.py", "spectra.py", "chemistry.py")},
        "rdkit": rdBase.rdkitVersion,
        "reference_spectra_indexed": {mode: len(entries) for mode, (_, entries) in index.items()},
        "blocks": [{"name": block.name, "family": block.family, "key": block.key, "smiles": block.smiles,
                    "train_refs": {polarity: len(refs.get((block.key, polarity), ())) for polarity in ("+", "-")},
                    "permuted_refs": {polarity: shifted[(block.key, polarity, block.family)].name
                                      for polarity in ("+", "-") if (block.key, polarity, block.family) in shifted}}
                   for block in all_blocks],
    }
    for name, (path, groups) in panels.items():
        out = args.out_dir / name if len(panels) > 1 or "=" in args.queries[0] else args.out_dir
        save_run(name, path, groups, search_blocks, index, refs, shifted, out, provenance)
    print(f"Done in {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
