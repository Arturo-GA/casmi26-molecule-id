"""Funciones compartidas de la compuerta 0 de la linea A (ver PROTOCOL.txt).

ps_consensus y ps_modcos son copia literal del modulo publico vt_core.py de ishankarnick (capa virtual con evidencia de
espectro del padre, notebook CASMI26 LB 0.512; codigo Apache 2.0 segun su autor). No se cambia ninguna constante.
"""
import re
from collections import Counter

import numpy as np
from rdkit import Chem

PS_ADD = ('[M+H]+', '[M-H]-'); PS_TOL = 0.02; PS_TOPK = 60
PS_MINM = 4                      # minimo de picos emparejados para contar la evidencia (cfg PS 'minm' del pipeline)
PS_ROWS = 6                      # espectros de libreria por (estructura, aducto) (cfg PS 'rows' del pipeline)
PPM = 5.0                        # ventana de masa de los padres candidatos (PROTOCOL)

MONO = dict(C=12.0, H=1.00782503223, N=14.00307400443, O=15.99491461957, S=31.9720711744)
EDITS = {                        # nombre: formula del grupo que se agrega (+) o se quita (-)
    'metilo': 'CH2', 'hidroxilo': 'O', 'H2': 'H2', 'H2O': 'H2O', 'acetilo': 'C2H2O', 'hexosa': 'C6H10O5',
    'desoxihexosa': 'C6H10O4', 'pentosa': 'C5H8O4', 'glucuronido': 'C6H8O6', 'prenilo': 'C5H8', 'CO2': 'CO2',
    'CH2O': 'CH2O', 'malonilo': 'C3H2O3', 'galoilo': 'C7H4O4', 'cafeoilo': 'C9H6O3', 'cumaroilo': 'C9H6O2',
    'feruloilo': 'C10H8O3', 'SO3': 'SO3', 'etilo': 'C2H4', 'CO': 'CO', 'NH': 'NH',
}
_TOK = re.compile(r'([A-Z][a-z]?)(\d*)')


def parse_formula(f):
    c = Counter()
    for el, n in _TOK.findall(f or ''):
        c[el] += int(n) if n else 1
    return c


def fkey(c):
    return tuple(sorted((k, v) for k, v in c.items() if v))


def edit_table():
    """[(nombre, signo, Counter del grupo, masa del grupo)]; signo +1: X = P + grupo; -1: X = P - grupo"""
    out = []
    for name, f in EDITS.items():
        c = parse_formula(f)
        m = sum(MONO[el] * n for el, n in c.items())
        out.append((name, +1, c, m)); out.append((name, -1, c, m))
    return out


def formula_step(fx, fp, group, sign):
    """formula(P) + signo * grupo == formula(X)"""
    t = Counter(fp)
    if sign > 0:
        t.update(group)
    else:
        t.subtract(group)
    return fkey(t) == fkey(fx)


def ps_consensus(rows):
    """rows: [(precursor_mz, mzs, intensities)] of one structure and adduct -> (precursor, mz[], unit-norm sqrt weights[]) or None"""
    prec = float(np.median([r[0] for r in rows])); acc = {}
    for _, mz, it in rows:
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
        ok = (mz < prec - 1.5) & (it > 0)
        if not ok.any():
            continue
        mz, it = mz[ok], np.sqrt(it[ok] / it[ok].max())
        for b, v in zip(np.round(mz / 0.01).astype(np.int64), it):
            acc[b] = acc.get(b, 0.0) + float(v)
    if len(acc) < 3:
        return None
    b = np.array(sorted(acc)); v = np.array([acc[x] for x in b])
    keep = np.sort(np.argsort(-v)[:PS_TOPK]); b, v = b[keep], v[keep]
    return prec, b * 0.01, v / np.linalg.norm(v)


def ps_modcos(a, b, shifted=True):
    """greedy modified cosine of two consensus spectra -> (score, matched peaks). shifted=False: control C3 (solo picos de igual m/z)"""
    pa, ma, wa = a; pb, mb, wb = b; shift = pa - pb; cand = []
    for d in ((0.0, shift) if (shifted and abs(shift) > PS_TOL) else (0.0,)):
        lo = np.searchsorted(mb, ma - d - PS_TOL, 'left'); hi = np.searchsorted(mb, ma - d + PS_TOL, 'right')
        for i in np.flatnonzero(hi > lo):
            for j in range(lo[i], hi[i]):
                cand.append((wa[i] * wb[j], i, j))
    cand.sort(reverse=True); ua, ub = set(), set(); s = 0.0; n = 0
    for p, i, j in cand:
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j); s += p; n += 1
    return s, n


def evidence(q, lib_specs, shifted=True):
    """q, lib_specs: {aducto: consenso}. Mejor coseno modificado entre aductos compartidos con >= PS_MINM picos (regla ps_evidence)."""
    best = 0.0
    for ad, qs in q.items():
        ls = lib_specs.get(ad)
        if ls is not None:
            sc, n = ps_modcos(qs, ls, shifted)
            if n >= PS_MINM and sc > best:
                best = sc
    return best


_GEN = Chem.AdjustQueryParameters.NoAdjustments()
_GEN.makeBondsGeneric = True


def contains(mx, mp):
    """La estructura con menos atomos pesados es subgrafo de la otra (atomos por elemento, enlaces de cualquier orden)."""
    if mx is None or mp is None:
        return False
    a, b = (mx, mp) if mx.GetNumHeavyAtoms() <= mp.GetNumHeavyAtoms() else (mp, mx)
    return b.HasSubstructMatch(Chem.AdjustQueryProperties(a, _GEN))


def best_true_rank(scores, labels):
    """Rango (empates por rango medio) del pariente verdadero mejor puntuado."""
    s = np.asarray(scores, float); y = np.asarray(labels, bool)
    top = s[y].max()
    return 1.0 + float((s > top).sum()) + 0.5 * float((s == top).sum() - 1)


def auc(scores, labels):
    s = np.asarray(scores, float); y = np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    gt = (pos[:, None] > neg[None, :]).sum(); eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def chance_topk(n, t, k):
    """P(al menos un verdadero en un top k aleatorio) con n candidatos y t verdaderos."""
    if t <= 0:
        return 0.0
    k = min(k, n); p = 1.0
    for i in range(k):
        p *= max(0.0, (n - t - i)) / (n - i)
    return 1.0 - p
