"""CASMI precursor and mass-index operations over experimental MS/MS."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

from chemistry import ELECTRON, ISOTOPE, PROTON, WATER, formula_mass


MZ_COL = "ms2_mzs"
IT_COL = "ms2_normalized_intensities"
TOL = 0.01
PPM = 10e-6
OFFSETS = {
    "[M+H]+": PROTON, "[M-H]-": -PROTON,
    "[M+Na]+": ISOTOPE["Na"] - ELECTRON, "[M+K]+": ISOTOPE["K"] - ELECTRON,
    "[M+NH4]+": ISOTOPE["N"] + 4 * ISOTOPE["H"] - ELECTRON,
    "[M+Cl]-": ISOTOPE["Cl"] + ELECTRON,
    "[M+CH2O2-H]-": formula_mass("CH2O2") - PROTON,
    "[M+C2H4O2-H]-": formula_mass("C2H4O2") - PROTON,
    "[M-H2O+H]+": PROTON - WATER, "[M-H2O-H]-": -PROTON - WATER,
    "[M-2H2O+H]+": PROTON - 2 * WATER,
}


@dataclass
class Spectrum:
    sid: str
    adduct: str
    precursor: float
    mz: np.ndarray
    weight: np.ndarray

    @property
    def polarity(self):
        return self.adduct[-1]

    @property
    def mass(self):
        return self.precursor - OFFSETS[self.adduct]


@dataclass
class Parent:
    smiles: str
    key: str
    mass: float
    spectrum: Spectrum


def make_spectrum(sid, adduct, precursor, mz, intensity, limit):
    if adduct not in OFFSETS or precursor is None or not np.isfinite(precursor):
        return None
    if mz is None or intensity is None or len(mz) != len(intensity) or not len(mz):
        return None
    mz = np.asarray(mz)
    intensity = np.asarray(intensity)
    valid = (np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0)
             & (mz >= 55) & (mz < precursor - 0.05))
    mz, intensity = mz[valid], intensity[valid]
    if not len(mz):
        return None
    intensity /= intensity.max()
    selected = np.argsort(-intensity, kind="stable")[:limit]
    selected = selected[intensity[selected] >= 0.003]
    selected = selected[np.argsort(mz[selected])]
    return Spectrum(str(sid), adduct, precursor, mz[selected], np.sqrt(intensity[selected]))


def read_queries(path):
    columns = ["molecule_id", "spectrum_id", "adduct", "precursor_mz", MZ_COL, IT_COL]
    groups = {}
    for row in pq.read_table(path, columns=columns).to_pylist():
        views = groups.setdefault(str(row["molecule_id"]), [])
        spectrum = make_spectrum(row["spectrum_id"], row["adduct"], row["precursor_mz"],
                                 row[MZ_COL], row[IT_COL], 64)
        if spectrum is not None:
            views.append(spectrum)
    return groups


def read_train(path, target_masses, block_keys, masked):
    file = pq.ParquetFile(path)
    by_polarity = defaultdict(list)
    block_refs = defaultdict(list)
    metadata = ["inchikey14", "normalized_smiles", "molecular_formula", "adduct", "precursor_mz"]
    row_offset = 0
    for group in range(file.num_row_groups):
        meta = file.read_row_group(group, columns=metadata)
        # The coarse band tolerates train precursor measurement error.
        precursors = meta["precursor_mz"].to_numpy()
        offsets = np.array([OFFSETS.get(a, np.nan) for a in meta["adduct"].to_pylist()])
        observed = precursors - offsets
        keys = np.asarray(meta["inchikey14"].to_pylist(), dtype=str)
        positions = np.searchsorted(target_masses, observed)
        lower = target_masses[np.maximum(positions - 1, 0)]
        upper = target_masses[np.minimum(positions, len(target_masses) - 1)]
        distances = np.minimum(abs(observed - lower), abs(observed - upper))
        is_block = np.isin(keys, list(block_keys))
        coarse = (np.isfinite(observed) & ((distances <= np.maximum(0.035, observed * 75e-6))
                                             | is_block))
        indices = np.flatnonzero(coarse)
        if len(indices):
            selected = meta.take(indices).to_pylist()
            exact_rows = []
            for index, row in zip(indices, selected):
                if row["inchikey14"] in masked or not row["normalized_smiles"]:
                    continue
                exact = formula_mass(row["molecular_formula"])
                if exact is None:
                    continue
                target_index = np.searchsorted(target_masses, exact)
                near = target_masses[max(0, target_index - 1):target_index + 1]
                if is_block[index] or np.min(abs(near - exact)) <= (exact + 300) * PPM:
                    exact_rows.append((index, row, exact))
            if exact_rows:
                spectra = file.read_row_group(group, columns=[MZ_COL, IT_COL])
                picked = spectra.take([index for index, _, _ in exact_rows]).to_pylist()
                for (index, row, exact), peaks in zip(exact_rows, picked):
                    spectrum = make_spectrum(f"train:{row_offset + index}", row["adduct"],
                                             row["precursor_mz"], peaks[MZ_COL], peaks[IT_COL], 32)
                    if spectrum is None:
                        continue
                    key = row["inchikey14"]
                    if key in block_keys:
                        block_refs[(key, spectrum.polarity)].append(spectrum)
                    by_polarity[spectrum.polarity].append(
                        Parent(row["normalized_smiles"], key, exact, spectrum)
                    )
        row_offset += meta.num_rows
        if (group + 1) % 4 == 0 or group + 1 == file.num_row_groups:
            print(f"Train: {group + 1}/{file.num_row_groups} row groups, "
                  f"{sum(map(len, by_polarity.values()))} indexed spectra", flush=True)
    index = {}
    for polarity, refs in by_polarity.items():
        refs.sort(key=lambda row: row.mass)
        index[polarity] = (np.array([row.mass for row in refs]), refs)
    return index, block_refs


def reverse_match(query, ref, ban=()):
    """One-to-one greedy peak matches and reverse cosine."""
    qi, ri = np.where(abs(query.mz[:, None] - ref.mz) <= TOL)
    if not len(qi):
        return 0.0, frozenset()
    ordered = np.argsort(-query.weight[qi] * ref.weight[ri], kind="stable")
    query_matched = set()
    ref_matched = set()
    dot = 0.0
    for q, r in zip(qi[ordered], ri[ordered]):
        if q in ban or q in query_matched or r in ref_matched:
            continue
        query_matched.add(int(q))
        ref_matched.add(int(r))
        dot += query.weight[q] * ref.weight[r]
    if not query_matched:
        return 0.0, frozenset()
    denominator = np.linalg.norm(query.weight[sorted(query_matched)]) * np.linalg.norm(ref.weight)
    return min(1.0, float(dot / denominator)), frozenset(query_matched)


def close_indices(mz, targets):
    if not len(targets):
        return frozenset()
    targets = np.sort(targets)
    positions = np.searchsorted(targets, mz)
    lo = targets[np.maximum(positions - 1, 0)]
    hi = targets[np.minimum(positions, len(targets) - 1)]
    return frozenset(np.flatnonzero(np.minimum(abs(mz - lo), abs(mz - hi)) <= TOL).tolist())
