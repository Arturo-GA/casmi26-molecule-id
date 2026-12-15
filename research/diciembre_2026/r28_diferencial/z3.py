"""Z-3: evidencia diferencial entre dos candidatas de la misma formula.
CPU, sin dependencias nuevas (numpy + rdkit, ya presentes en Kaggle).
Usa frag_ext.fragments de /mnt/project-files/investigacion/r26_frag_ext/frag_ext.py.

Columnas del test: ms2_mzs, ms2_normalized_intensities, precursor_mz, adduct,
ionization_mode, collision_energy_ev. Reusar select_spectra de cell_09.py.
"""
import math
import numpy as np
from frag_ext import fragments, PROTON, H, _polarity

C_COST = 150.0      # kcal/mol; escala del descuento por coste de ruptura
LO = 60.0           # ventana util inferior
PREC_MARGIN = 5.0   # ventana util superior: precursor - 5
BETA = 0.59         # exponente de intensidad (MetFrag)
EPS = 0.05          # evita dividir por cero y premia presencia sobre ausencia


def exclusive(smiles_i, smiles_j, prec, mode):
    """Masas ionizadas exclusivas de i frente a j, con su coste minimo."""
    pol = _polarity(mode)
    fi, fj = fragments(smiles_i), fragments(smiles_j)
    if not fi or not fj:
        return None, None
    def table(fr):
        d = {}
        for m, c in fr:
            k = round(m, 2)
            if k not in d or c < d[k]:
                d[k] = c
        return d
    ti, tj = table(fi), table(fj)
    hi = PREC_MARGIN
    def pick(a, b):
        out = {}
        for k, c in a.items():
            if k in b:
                continue
            ion = k + pol * PROTON
            if LO <= ion <= prec - hi:
                out[ion] = c
        return out
    return pick(ti, tj), pick(tj, ti)


def _evidence(masses, mz, it, ppm=10.0, dalton=0.005, kmax=2):
    """Suma de it^BETA * exp(-coste/C) sobre las masas exclusivas observadas."""
    if not masses:
        return 0.0, 0
    ev = 0.0
    hits = 0
    for m, cost in masses.items():
        best = 0.0
        for k in range(-kmax, kmax + 1):
            target = m + k * H
            tol = max(target * ppm * 1e-6, dalton)
            d = np.abs(mz - target)
            j = int(np.argmin(d))
            if d[j] <= tol:
                best = max(best, float(it[j]))
        if best > 0.0:
            ev += (best ** BETA) * math.exp(-cost / C_COST)
            hits += 1
    return ev, hits


def z3_pair(smiles_i, smiles_j, spectra):
    """Devuelve (z3, voto, picos_i, picos_j). z3>0 favorece a i.
    spectra: lista de dicts {'mz','it','prec','mode'} como los de select_spectra."""
    vals = []
    hi_tot = hj_tot = 0
    for sp in spectra:
        mz = np.asarray(sp['mz'], dtype=float)
        it = np.asarray(sp['it'], dtype=float)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        mz, it = mz[ok], it[ok]
        if len(mz) < 3:
            continue
        prec = float(sp.get('prec') or mz.max())
        ei, ej = exclusive(smiles_i, smiles_j, prec, sp.get('mode', 'positive'))
        if ei is None:
            return None
        # el precursor no informa
        keep = np.abs(mz - prec) > 0.5
        mz, it = mz[keep], it[keep]
        if len(mz) < 3:
            continue
        evi, hi = _evidence(ei, mz, it)
        evj, hj = _evidence(ej, mz, it)
        hi_tot += hi
        hj_tot += hj
        vals.append((evi - evj) / (evi + evj + EPS))
    if not vals:
        return None
    z = float(np.mean(vals))
    voto = float(np.mean([1.0 if v > 0 else 0.0 for v in vals]))
    return z, voto, hi_tot, hj_tot
