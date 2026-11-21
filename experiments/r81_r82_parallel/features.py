"""Shared, deterministic features for Kaggle training and blind local inference."""
from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

ADDUCTS = ("[M+H]+", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M-H2O+H]+", "[M-2H2O+H]+",
           "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-")
SIGNS = (slice(0, 6), slice(6, 10))
FP_SIZE = 2048
MZ_BINS = 512
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_SIZE, includeChirality=False)


@lru_cache(maxsize=8192)
def fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() == 0:
        return None
    return GEN.GetFingerprintAsNumPy(mol)


def spectrum_vector(precursor, mz, intensity):
    mz, intensity = np.asarray(mz, dtype=float), np.asarray(intensity, dtype=float)
    keep = (mz > 0) & (mz < precursor - .5) & (intensity >= .01) & np.isfinite(intensity)
    if keep.sum() < 5:
        return None
    mz, intensity = mz[keep], np.sqrt(intensity[keep])
    product = np.floor(mz + .5).astype(int)
    loss = np.floor(precursor - mz + .5).astype(int)
    vector = np.zeros(2 * MZ_BINS, dtype=np.float32)
    for bins, offset in [(product, 0), (loss, MZ_BINS)]:
        ok = (bins >= 1) & (bins < MZ_BINS)
        np.add.at(vector, offset + bins[ok], intensity[ok])
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else None


def condition_pair(rows):
    selected = {}
    for obs in rows:
        ev = obs["collision_energy_ev"]
        if (obs["adduct"] != "[M+H]+" or obs["ionization_mode"] != "positive" or obs["instrument_type"] != "timsTOF"
                or obs["collision_energy_orig_units"] != "eV" or ev is None or len(ev) != 1 or ev[0] not in (40., 60.)):
            continue
        vec = spectrum_vector(obs["precursor_mz"], obs["ms2_mzs"], obs["ms2_normalized_intensities"])
        if vec is None:
            continue
        priority = (-len(obs["ms2_mzs"]), str(obs["spectrum_id"]))
        if ev[0] not in selected or priority < selected[ev[0]][0]:
            selected[ev[0]] = (priority, obs["precursor_mz"], vec)
    if len(selected) != 2:
        return None
    _, low_prec, low = selected[40.]
    _, hi_prec, high = selected[60.]
    if abs(low_prec - hi_prec) > max(.003, low_prec * 15e-6):
        return None
    return float((low_prec + hi_prec) / 2), high - low


def adduct_profile(rows, supported):
    inds = {ADDUCTS.index(r["adduct"]) for r in rows if r["adduct"] in ADDUCTS}
    return tuple(sorted(i for i in inds if i not in (0, 6) and supported[i]))


def log_probabilities(logits, supported):
    values = np.asarray(logits, dtype=np.float32).copy()
    values[..., ~np.asarray(supported, dtype=bool)] = -1e4
    for group in SIGNS:
        part = values[..., group]
        maximum = part.max(axis=-1, keepdims=True)
        part -= maximum + np.log(np.exp(part - maximum).sum(axis=-1, keepdims=True))
    return values


def center_angular_score(prediction, observation, mean):
    delta = observation - mean
    norm = np.linalg.norm(prediction, axis=-1) * np.linalg.norm(delta)
    return (prediction @ delta) / np.maximum(norm, 1e-8)


def forward(weights, fingerprints):
    hidden = np.maximum(fingerprints @ weights["w1"].T + weights["b1"], 0.)
    return hidden @ weights["w2"].T + weights["b2"]
