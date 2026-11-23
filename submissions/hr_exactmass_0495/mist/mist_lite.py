"""Standalone inference for a MIST encoder: MS/MS peaks + a formula hypothesis -> Morgan-4096 bit probabilities, and
a score for every candidate of a list (cosine between the probabilities read with the candidate's own formula and the
candidate's bits).

Needs numpy, torch, rdkit and the model package `mist_scaled` shipped next to this file (the `scaled` model of
coleygroup/MIST as vendored in coleygroup/FRIGID, MIT licence, copied unchanged). The featurisation below re-implements
the repository's functions (mist.utils.chem_utils / spectra_utils, Apache-2.0 / MIT) without its other dependencies:
merge peaks at 4 decimals, drop m/z above the precursor + 1, max-normalise, square root, keep the 60 most intense above
0.001, assign each peak the nearest sub-formula of the hypothesis (plus adduct) within 20 ppm, keep the ten most
intense annotated peaks and append one CLS token with the whole formula. Positive adducts only.
"""
import functools
import re

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
VALID_ELEMENTS = ['C', 'H', 'As', 'B', 'Br', 'Cl', 'Co', 'F', 'Fe', 'I', 'K', 'N', 'Na', 'O', 'P', 'S', 'Se', 'Si']
_PT = Chem.GetPeriodicTable()
MASSES = np.array([_PT.GetMostCommonIsotopeMass(e) for e in VALID_ELEMENTS])
EL = {e: i for i, e in enumerate(VALID_ELEMENTS)}
E_MASS = 0.00054858
ION_LST = ['[M+H]+', '[M+Na]+', '[M+K]+', '[M-H2O+H]+', '[M+H3N+H]+', '[M]+', '[M-H4O2+H]+']
ION_REMAP = {'[M+NH4]+': '[M+H3N+H]+', 'M+H': '[M+H]+', 'M+Na': '[M+Na]+', 'M+H-H2O': '[M-H2O+H]+', 'M-H2O+H': '[M-H2O+H]+', 'M+NH4': '[M+H3N+H]+',
             'M-2H2O+H': '[M-H4O2+H]+', '[M-2H2O+H]+': '[M-H4O2+H]+'}
_M = dict(zip(VALID_ELEMENTS, MASSES))
ION_MASS = {'[M+H]+': _M['H'] - E_MASS, '[M+Na]+': _M['Na'] - E_MASS, '[M+K]+': _M['K'] - E_MASS, '[M-H2O+H]+': -_M['O'] - _M['H'] - E_MASS,
            '[M+H3N+H]+': _M['N'] + _M['H'] * 4 - E_MASS, '[M]+': 0 - E_MASS, '[M-H4O2+H]+': -_M['O'] * 2 - _M['H'] * 3 - E_MASS}
RDBE = np.zeros(len(VALID_ELEMENTS))
for _e, _w in zip(['C', 'N', 'P', 'H', 'Cl', 'Br', 'I', 'F'], [2, 1, 1, -1, -1, -1, -1, -1]):
    RDBE[EL[_e]] = _w
_RX = re.compile(r'([A-Z][a-z]*)([0-9]*)')
MAXP, THR = 10, 0.187


def std_adduct(a):
    a = str(a).replace(' ', '')
    a = ION_REMAP.get(a, a)
    return a if a in ION_LST else None


def formula_to_dense(formula):
    v = np.zeros(len(VALID_ELEMENTS))
    for el, n in _RX.findall(formula):
        v[EL[el]] += 1 if n == '' else int(n)          # KeyError: element the model does not represent
    return v


@functools.lru_cache(maxsize=64)
def subsets_sorted(formula):
    """Every sub-formula with a non-negative ring/double-bond count, sorted by mass."""
    dense = formula_to_dense(formula)
    cross = np.zeros((1, len(dense)))
    for i in np.flatnonzero(dense > 0):
        step = np.zeros((int(dense[i]) + 1, len(dense)))
        step[:, i] = np.arange(int(dense[i]) + 1)
        cross = (cross[None, :, :] + step[:, None, :]).reshape(-1, len(dense))
    cross = cross[1 + 0.5 * cross.dot(RDBE) >= 0]
    masses = cross.dot(MASSES)
    o = np.argsort(masses, kind='stable')
    return cross[o], masses[o]


def n_subsets(formula):
    d = formula_to_dense(formula)
    return float(np.prod(d[d > 0] + 1))


def process_spec(mz, inten, parent_mz, max_peaks=60, thresh=0.001):
    """Peaks -> [n, 2] (m/z, sqrt of max-normalised intensity), the repository's process_spec_file for one spectrum."""
    mz, inten = np.asarray(mz, np.float64), np.asarray(inten, np.float64)
    if mz.size == 0:
        return None
    key = np.round(mz, 4)
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    top = np.zeros(len(first))
    np.maximum.at(top, inv, inten)
    order = np.sort(first)                                # first occurrences, in the original order
    rank = np.empty(len(first), int)
    rank[np.argsort(first)] = np.arange(len(first))
    it = np.empty(len(first))
    it[rank] = top
    m = mz[order]
    keep = m <= parent_mz + 1
    m, it = m[keep], it[keep]
    if m.size == 0 or it.max() <= 0:
        return None
    it = np.sqrt(it / it.max())
    o = np.argsort(it)[::-1][:max_peaks]
    m, it = m[o], it[o]
    ok = it > thresh
    return np.column_stack([m[ok], it[ok]])


def tokens(mz, inten, parent_mz, formula, ion, ppm=20.0):
    """-> (form_vec [n,18] float32, intens [n] float32, ion index, annotated fragments); fragments by intensity, CLS last."""
    spec = process_spec(mz, inten, parent_mz)
    root = formula_to_dense(formula)
    if spec is None or len(spec) == 0:
        fr, it = np.zeros((0, len(root))), np.zeros(0)
    else:
        cross, masses = subsets_sorted(formula)
        mi = masses + ION_MASS[ion]
        sm, si = spec[:, 0], spec[:, 1]
        j = np.searchsorted(mi, sm)
        j0, j1 = np.clip(j - 1, 0, len(mi) - 1), np.clip(j, 0, len(mi) - 1)
        pick = np.where(np.abs(sm - mi[j0]) <= np.abs(mi[j1] - sm), j0, j1)
        ok = np.abs(sm - mi[pick]) / np.maximum(sm, 200.0) * 1e6 < ppm
        fr, it = cross[pick[ok]], si[ok]
    order = np.argsort(it)[::-1][:MAXP]
    return (np.concatenate([fr[order], root[None]], 0).astype(np.float32), np.concatenate([it[order], [1.0]]).astype(np.float32), ION_LST.index(ion), len(order))


def batch_of(items, device='cpu'):
    n = len(items)
    L = max(len(x[1]) for x in items)
    fv, it = torch.zeros(n, L, len(VALID_ELEMENTS)), torch.zeros(n, L)
    ty, io, npk = torch.zeros(n, L, dtype=torch.long), torch.zeros(n, L), torch.zeros(n, dtype=torch.long)
    for i, x in enumerate(items):
        k = len(x[1])
        fv[i, :k] = torch.from_numpy(x[0])
        it[i, :k] = torch.from_numpy(x[1])
        ty[i, k - 1] = 3
        io[i, :k] = x[2]
        npk[i] = k
    return {k: v.to(device) for k, v in dict(form_vec=fv, intens=it, types=ty, ion_vec=io, num_peaks=npk, instruments=torch.zeros(n)).items()}


def _scaled_class():
    """ScaledMIST from the package folder `mist_scaled/` or, when the dataset is flat (the Kaggle CLI skips folders by
    default), from the same files stored next to this one as `mist_scaled__<module>.py`."""
    try:
        from mist_scaled import ScaledMIST
        return ScaledMIST
    except ImportError:
        pass
    import importlib.util
    import os
    import sys
    import types
    here = os.path.dirname(os.path.abspath(__file__))
    pkg = types.ModuleType('mist_scaled')
    pkg.__path__ = []                      # a package, so the relative imports of its modules resolve
    pkg.__package__ = 'mist_scaled'
    sys.modules['mist_scaled'] = pkg
    for name in ('chemistry', 'form_embedders', 'transformer_layer', 'modules', 'scaled_mist'):
        spec = importlib.util.spec_from_file_location(f'mist_scaled.{name}', os.path.join(here, f'mist_scaled__{name}.py'))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        setattr(pkg, name, mod)
        spec.loader.exec_module(mod)
    return sys.modules['mist_scaled.scaled_mist'].ScaledMIST


def load_model(path, device='cpu'):
    """Checkpoint written by this project: {'config': {'model': {...}}, 'ema_model': state_dict} with plain types only."""
    ScaledMIST = _scaled_class()
    ck = torch.load(path, map_location='cpu', weights_only=True)
    model = ScaledMIST(**ck['config']['model'])
    model.load_state_dict(ck['ema_model'], strict=True)
    return model.to(device).eval()


def formula_of(mol):
    return CalcMolFormula(mol).replace('+', '').replace('-', '')


def predict(model, spectra, formulas, device='cpu', ppm=20.0, batch=512, max_subsets=4e6):
    """spectra: list of (adduct, precursor_mz, mz, intensity) of ONE molecule; formulas: hypotheses.
    -> {formula: mean bit probabilities over the usable spectra (float32 [4096])}; hypotheses that cannot be read are absent."""
    items, owner = [], []
    for f in formulas:
        try:
            if n_subsets(f) > max_subsets:
                continue
        except KeyError:
            continue
        for a, pm, mz, it in spectra:
            ion = std_adduct(a)
            if ion is None:
                continue
            items.append(tokens(mz, it, float(pm), f, ion, ppm))
            owner.append(f)
    out, cnt = {}, {}
    with torch.inference_mode():
        for b in range(0, len(items), batch):
            p = model(batch_of(items[b:b + batch], device))[0].float().cpu().numpy()
            for f, row in zip(owner[b:b + batch], p):
                out[f] = out.get(f, 0) + row
                cnt[f] = cnt.get(f, 0) + 1
    return {f: (out[f] / cnt[f]).astype(np.float32) for f in out}


def score_candidates(model, spectra, smiles_list, device='cpu', ppm=20.0):
    """Cosine between the probabilities (read with each candidate's formula) and the candidate's Morgan-4096 bits.
    -> float array aligned with smiles_list; nan where the candidate or its formula cannot be read."""
    info = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is None:
            info.append((None, None))
            continue
        on = np.array(list(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=4096).GetOnBits()), np.int64)
        info.append((formula_of(m), on))
    probs = predict(model, spectra, sorted({f for f, _ in info if f}), device, ppm)
    sc = np.full(len(smiles_list), np.nan)
    for i, (f, on) in enumerate(info):
        p = probs.get(f)
        if p is None or on is None or len(on) == 0:
            continue
        sc[i] = float(p[on].sum() / max(float(np.linalg.norm(p)) * np.sqrt(len(on)), 1e-9))
    return sc
