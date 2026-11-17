"""Bounded graph cuts and balanced mass hypotheses; no certified ion mechanisms.

No target identities, spectra, reference libraries, or scores select graph cuts.
The 32 coordinates summarize parent atom environments on each side of a cut.
"""
from __future__ import annotations

import hashlib
import itertools
import math

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

MAX_FRAGMENTS = 64
MAX_CUT_STATES = 1024
H_MASS = 1.00782503223
PROTON = 1.007276466621
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=32)
PT = Chem.GetPeriodicTable()
RDLogger.DisableLog('rdApp.*')


def _component(adjacency, start, removed):
    seen = {start}
    pending = [start]
    while pending:
        u = pending.pop()
        for v, edge in adjacency[u]:
            if edge not in removed and v not in seen:
                seen.add(v)
                pending.append(v)
    return frozenset(seen)


def describe(smiles):
    """Return fixed structural inventory, or an explicit unsupported reason."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {'status': 'PARSE_UNKNOWN'}
    Chem.RemoveStereochemistry(mol)
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol, canonical=True))
    if mol is None:
        return {'status': 'CANONICAL_GRAPH_UNKNOWN'}
    mol = Chem.RemoveHs(mol)
    n = mol.GetNumAtoms()
    if n < 2 or n > 100 or len(Chem.GetMolFrags(mol)) != 1:
        return {'status': 'UNSUPPORTED_SIZE_OR_COMPONENTS'}
    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        return {'status': 'DUMMY_UNKNOWN'}
    if Chem.GetFormalCharge(mol) != 0:
        return {'status': 'UNSUPPORTED_FORMAL_CHARGE'}
    adjacency = [[] for _ in range(n)]
    edges = []
    for bond in mol.GetBonds():
        u, v, idx = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetIdx()
        adjacency[u].append((v, idx)); adjacency[v].append((u, idx))
        if mol.GetAtomWithIdx(u).GetAtomicNum() != 1 and mol.GetAtomWithIdx(v).GetAtomicNum() != 1:
            edges.append((idx, u, v))
    masses, hydrogens = [], []
    for atom in mol.GetAtoms():
        z, isotope = atom.GetAtomicNum(), atom.GetIsotope()
        mass = PT.GetMassForIsotope(z, isotope) if isotope else PT.GetMostCommonIsotopeMass(z)
        h = atom.GetTotalNumHs(includeNeighbors=False)
        masses.append(mass + h * H_MASS)
        hydrogens.append(h + int(z == 1 and isotope in (0, 1)))
    total_mass = float(sum(masses)); total_h = sum(hydrogens)
    universe = frozenset(range(n))
    candidates = {}
    states = 0
    possible_states = len(edges) + len(edges) * (len(edges) - 1) // 2
    cuts = itertools.chain(((e,) for e in edges), itertools.combinations(edges, 2))
    for cut in cuts:
        if states >= MAX_CUT_STATES:
            break
        states += 1
        removed = {e[0] for e in cut}
        side = _component(adjacency, cut[0][1], removed)
        if side == universe:
            continue
        complement = universe - side
        # Exactly two connected pieces. Three-piece removals are outside this pilot.
        if _component(adjacency, min(complement), removed) != complement:
            continue
        for selected in (side, complement):
            old = candidates.get(selected)
            if old is None or len(cut) < old:
                candidates[selected] = len(cut)
    ordered = sorted(candidates, key=lambda s: hashlib.sha256(
        ('FSG01|' + ','.join(map(str, sorted(s)))).encode()).digest())[:MAX_FRAGMENTS]
    fcontext = np.zeros((MAX_FRAGMENTS, 32), np.float32)
    ccontext = np.zeros_like(fcontext)
    fm = np.zeros(MAX_FRAGMENTS, np.float64)
    cm = np.zeros_like(fm)
    fh = np.zeros(MAX_FRAGMENTS, np.int16)
    ch = np.zeros_like(fh)
    cut_count = np.zeros(MAX_FRAGMENTS, np.float32)
    mask = np.zeros(MAX_FRAGMENTS, bool)
    def context(side):
        fp = np.asarray(FP.GetCountFingerprintAsNumPy(mol, fromAtoms=sorted(side)), dtype=np.float32)
        norm = float(np.linalg.norm(fp))
        return fp / norm if norm else fp
    for i, side in enumerate(ordered):
        complement = universe - side
        fcontext[i], ccontext[i] = context(side), context(complement)
        fm[i] = sum(masses[a] for a in side); cm[i] = total_mass - fm[i]
        fh[i] = sum(hydrogens[a] for a in side); ch[i] = total_h - fh[i]
        cut_count[i] = candidates[side]; mask[i] = True
    return dict(status='OK' if mask.any() else 'NO_TWO_COMPONENT_CUT', fcontext=fcontext,
                ccontext=ccontext, fragment_mass=fm, complement_mass=cm, fragment_h=fh,
                complement_h=ch, cuts=cut_count, mask=mask, parent_mass=total_mass,
                evaluated_cut_states=states, possible_cut_states=possible_states,
                unique_oriented_fragments=len(candidates), kept_fragments=len(ordered),
                cut_enumeration_censored=states < possible_states,
                inventory_censored=len(candidates) > MAX_FRAGMENTS)


def observations(inventory, spectra):
    """All valid H+ peaks, equal view weights; fixed 10ppm or 0.01Da windows.

H transfers conserve total elemental composition. They are latent formula
hypotheses, not sanitized ion structures or an assertion of a physical path.
No claim of independent evidence is made when two windows share a peak.
"""
    obs = np.zeros((MAX_FRAGMENTS, 12), np.float32)
    if inventory['status'] != 'OK':
        return obs, 0
    variants = np.arange(-2, 3, dtype=np.float64)
    fm = inventory['fragment_mass'][:, None] + variants * H_MASS + PROTON
    cm = inventory['complement_mass'][:, None] - variants * H_MASS + PROTON
    valid = (inventory['mask'][:, None] & (inventory['fragment_h'][:, None] + variants >= 0)
             & (inventory['complement_h'][:, None] - variants >= 0) & (fm > 0) & (cm > 0))
    count = 0
    for spectrum in spectra:
        if spectrum['adduct'] != '[M+H]+':
            continue
        mz = np.asarray(spectrum['mzs'], np.float64)
        intensity = np.asarray(spectrum['intensities'], np.float64)
        if mz.shape != intensity.shape or mz.ndim != 1:
            continue
        ok = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
        mz, intensity = mz[ok], intensity[ok]
        total = float(intensity.sum())
        if not len(mz) or not math.isfinite(total) or total <= 0:
            continue
        order = np.argsort(mz, kind='stable'); mz = mz[order]; intensity = intensity[order] / total
        cumulative = np.r_[0.0, np.cumsum(intensity)]
        for start, theoretical in ((0, fm), (5, cm)):
            tolerance = np.maximum(0.01, theoretical * 10e-6)
            lo = np.searchsorted(mz, theoretical - tolerance, side='left')
            hi = np.searchsorted(mz, theoretical + tolerance, side='right')
            support = np.clip(cumulative[hi] - cumulative[lo], 0, 1)
            obs[:, start:start + 5] += np.where(valid, support, 0).astype(np.float32)
        count += 1
    if count:
        obs[:, :10] /= count
    obs[:, 10] = inventory['cuts'] / 2
    obs[:, 11] = inventory['fragment_mass'] / inventory['parent_mass']
    obs[~inventory['mask']] = 0
    return obs, count
