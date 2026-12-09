"""Audit atom masks and mass-compatible peaks in a bounded local HDF5 prefix."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles


RDLogger.DisableLog("rdApp.*")
ELECTRON = 0.000548579909
PROTON = 1.007276466621
HYDROGEN = 1.00782503223
ADDUCTS = {
    "[M-H]-": (-PROTON, ELECTRON),
    "[M+Na]+": (22.989769282 - ELECTRON, -ELECTRON, PROTON),
}


def records(data):
    text = data.decode("latin1")
    decoder = json.JSONDecoder(parse_constant=lambda _: None)
    seen = set()
    for match in re.finditer(r'\{"root_canonical_smiles"', text):
        try:
            record, end = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        fragment = text[match.start():end]
        if fragment not in seen:
            seen.add(fragment)
            yield record


def mask_masses(mol, mask, atom_masses):
    selected = [i for i in range(mol.GetNumAtoms()) if mask & (1 << i)]
    if len(selected) < 3 or len(selected) == mol.GetNumAtoms():
        return None
    selected_set = set(selected)
    remaining = selected_set.copy()
    stack = [remaining.pop()]
    cuts = 0.0
    while stack:
        atom = mol.GetAtomWithIdx(stack.pop())
        for bond in atom.GetBonds():
            neighbor = bond.GetOtherAtomIdx(atom.GetIdx())
            if neighbor in remaining:
                remaining.remove(neighbor)
                stack.append(neighbor)
            elif neighbor not in selected_set:
                cuts += bond.GetBondTypeAsDouble()
    if remaining:
        return None
    # A bounded plausibility check, separate from the MAGMa valence model.
    span = min(int(cuts), 2)
    mass = sum(atom_masses[i] for i in selected)
    bound_h = sum(mol.GetAtomWithIdx(i).GetTotalNumHs() for i in selected)
    return [mass + delta * HYDROGEN for delta in range(-min(bound_h, span), span + 1)]


def atom_mass(atom, periodic):
    element = atom.GetAtomicNum()
    isotope = atom.GetIsotope()
    mass = periodic.GetMassForIsotope(element, isotope) if isotope else periodic.GetMostCommonIsotopeMass(element)
    return mass + atom.GetTotalNumHs() * HYDROGEN


def prepare(record):
    smiles = record["root_canonical_smiles"]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return None
    ion = record["adduct"]
    periodic = Chem.GetPeriodicTable()
    atom_masses = [atom_mass(atom, periodic) for atom in mol.GetAtoms()]
    predicted = []
    for mask in {f["frag"] for f in record["frags"].values()}:
        if not isinstance(mask, int) or not 0 < mask < (1 << mol.GetNumAtoms()):
            continue
        masses = mask_masses(mol, mask, atom_masses)
        if masses is None:
            continue
        for mass in masses:
            predicted.extend((mass + delta, mask, mode) for mode, delta in enumerate(ADDUCTS[ion]))
    predicted.sort()
    precursor = ExactMolWt(mol) + ADDUCTS[ion][0]
    peaks = []
    for mz, intensity in record["raw_spec"]:
        if mz and intensity and mz > 0 and intensity > 0 and isfinite(mz) and isfinite(intensity):
            if abs(mz - precursor) > max(0.02, precursor * 20e-6):
                peaks.append(mz)
    return {
        "key": Chem.MolToInchiKey(mol)[:14], "scaffold": MurckoScaffoldSmiles(mol=mol),
        "mass": ExactMolWt(mol), "peaks": peaks, "predicted": predicted,
    }


def matches(row, peaks):
    predicted = row["predicted"]
    masses = [p[0] for p in predicted]
    result = Counter({"peaks": len(peaks)})
    for mz in peaks:
        lo = bisect_left(masses, mz * (1 - 20e-6))
        hi = bisect_right(masses, mz * (1 + 20e-6))
        nearby = predicted[lo:hi]
        masks = {p[1] for p in nearby}
        if masks:
            result["compatible"] += 1
        if len(masks) == 1:
            result["unique_mask"] += 1
            if {p[2] for p in nearby} == {0}:
                result["unique_mask_retained_adduct_only"] += 1
        elif masks:
            result["ambiguous_mask"] += 1
    return result


def summarize(prepared):
    totals = defaultdict(Counter)
    for row in prepared:
        donors = [
            donor for donor in prepared
            if donor["key"] != row["key"] and donor["peaks"]
            and abs(row["mass"] - donor["mass"]) >= 1.0
        ]
        if not donors or not row["peaks"]:
            continue
        donor = min(donors, key=lambda d: abs(row["mass"] - d["mass"]))
        count = min(len(row["peaks"]), len(donor["peaks"]))
        totals["real"].update(matches(row, row["peaks"][:count]))
        totals["donor"].update(matches(row, donor["peaks"][:count]))
        totals["separation"]["paired_views"] += 1
        totals["separation"]["donors_within_10_Da"] += abs(row["mass"] - donor["mass"]) <= 10
    return {
        "parsed_molecules": len({r["key"] for r in prepared}),
        "scaffolds": len({r["scaffold"] for r in prepared if r["scaffold"]}),
        "views_with_peaks": sum(bool(r["peaks"]) for r in prepared),
        **totals,
    }


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=root / "part3_hdf5_prefix.bin")
    parser.add_argument("--out", type=Path, default=root / "physical_audit.json")
    args = parser.parse_args()
    data = args.prefix.read_bytes()
    raw = Counter()
    rows = defaultdict(list)
    schemas = Counter()
    multiple = Counter()
    for record in records(data):
        ion = record["adduct"]
        raw[ion] += 1
        schemas.update("+".join(sorted(f)) for f in record["frags"].values())
        multiple[ion] += len(record["frags"]) > 1
        if ion in ADDUCTS:
            row = prepare(record)
            if row is not None:
                rows[ion].append(row)
    report = {
        "prefix_bytes": len(data), "prefix_sha256": sha256(data).hexdigest(),
        "distinct_serialized_records": dict(raw), "views_with_multiple_masks": dict(multiple),
        "fragment_field_shapes": dict(schemas),
        "bounded_mass_check": {ion: summarize(prepared) for ion, prepared in rows.items()},
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
