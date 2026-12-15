"""Z-1 (castigo por intensidad no explicada) y Z-2 (coste de ruptura vs energia de aparicion).
CPU, sin modelos. Columnas del test: ms2_mzs, ms2_normalized_intensities, precursor_mz,
adduct, ionization_mode, collision_energy_ev."""
import math, itertools
from functools import lru_cache
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
RDLogger.DisableLog('rdApp.*')

PROTON = 1.00727646
H = 1.00782503

# energias de disociacion aproximadas por tipo de enlace (kcal/mol), suficientes para ordenar
BDE = {('C','C',1):83.,('C','C',2):146.,('C','C',1.5):120.,('C','O',1):85.,('C','O',2):177.,
       ('C','O',1.5):110.,('C','N',1):73.,('C','N',2):147.,('C','N',1.5):100.,('C','S',1):65.,
       ('O','O',1):35.,('N','N',1):39.,('C','Cl',1):81.,('C','Br',1):68.,('C','F',1):116.,
       ('N','O',1):53.,('O','S',1):80.,('C','P',1):63.,('C','I',1):51.}
def bde(b):
    a1,a2=sorted([b.GetBeginAtom().GetSymbol(),b.GetEndAtom().GetSymbol()])
    o=1.5 if b.GetIsAromatic() else b.GetBondTypeAsDouble()
    return BDE.get((a1,a2,o)) or BDE.get((a1,a2,1.)) or 80.

def _polarity(mode):
    """Acepta 1/-1 o 'positive'/'negative' (columna ionization_mode del test)."""
    if isinstance(mode, str):
        return -1.0 if mode.strip().lower().startswith('neg') else 1.0
    return 1.0 if float(mode) >= 0 else -1.0

@lru_cache(maxsize=20000)
def fragments(smiles, depth=2):
    """Devuelve [(masa neutra del fragmento, coste de ruptura)] para 1 y 2 cortes."""
    m = Chem.MolFromSmiles(smiles)
    if m is None: return ()
    out = {}
    bonds = [b for b in m.GetBonds()]
    idx = [b.GetIdx() for b in bonds]
    cost = {b.GetIdx(): bde(b) for b in bonds}
    combos = [(i,) for i in idx]
    if depth >= 2:
        combos += list(itertools.combinations(idx, 2))
    for cmb in combos:
        # un solo corte en anillo no separa nada: RDKit lo refleja solo
        try:
            fm = Chem.FragmentOnBonds(m, list(cmb), addDummies=False)
            pieces = Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=False)
        except Exception:
            continue
        if len(pieces) < 2: continue
        c = sum(cost[i] for i in cmb)
        for p in pieces:
            try: mass = ExactMolWt(p)
            except Exception: continue
            k = round(mass, 4)
            if k not in out or c < out[k]: out[k] = c
    return tuple(sorted(out.items()))

def ion_masses(frag_mass, mode, h_shifts=(-2,-1,0,1,2)):
    s = PROTON if mode > 0 else -PROTON
    return [frag_mass + s + k*H for k in h_shifts]

def explain(smiles, mz, it, prec, mode, ppm=10., dalton=0.005, int_floor=0.01, prec_win=0.5):
    """Marca cada pico como explicado o no y devuelve el coste minimo de ruptura por pico."""
    fr = fragments(smiles)
    if not fr: return None
    keep = (it >= int_floor) & (np.abs(mz - prec) > prec_win)
    mz, it = mz[keep], it[keep]
    if len(mz) < 3: return None
    cost = np.full(len(mz), np.nan)
    pol = _polarity(mode)
    masses = np.array([f[0] for f in fr]); costs = np.array([f[1] for f in fr])
    for i, (m_, _) in enumerate(zip(mz, it)):
        tol = max(m_ * ppm * 1e-6, dalton)
        best = np.inf
        for k in (-2,-1,0,1,2):
            d = np.abs(masses + pol * PROTON + k*H - m_)
            j = np.where(d <= tol)[0]
            if len(j): best = min(best, float(costs[j].min()))
        if math.isfinite(best): cost[i] = best
    return mz, it, cost

def z1_score(smiles, spectra, alpha=1.84, beta=0.59, lam=1.0):
    """explicado - lam * no explicado, con los pesos de MetFrag."""
    num = den = 0.0
    for sp in spectra:
        e = explain(smiles, sp['mz'], sp['it'], sp['prec'], sp['mode'])
        if e is None: continue
        mz, it, cost = e
        w = (mz / sp['prec']) ** alpha * (it ** beta)
        ok = np.isfinite(cost)
        num += float(w[ok].sum() - lam * w[~ok].sum())
        den += float(w.sum())
    return num / den if den > 0 else float('nan')

def _rank_avg(x):
    """Rangos con promedio en empates, sin scipy."""
    a = np.asarray(x, dtype=float)
    order = np.argsort(a, kind='mergesort')
    rk = np.empty(len(a), dtype=float)
    rk[order] = np.arange(1, len(a) + 1, dtype=float)
    # promediar empates
    srt = a[order]
    i = 0
    while i < len(srt):
        j = i
        while j + 1 < len(srt) and srt[j + 1] == srt[i]:
            j += 1
        if j > i:
            rk[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return rk

def _spearman(x, y):
    """Spearman = Pearson sobre rangos promediados. Sin dependencias nuevas."""
    rx = _rank_avg(x); ry = _rank_avg(y)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    d = math.sqrt(float((rx * rx).sum()) * float((ry * ry).sum()))
    return float((rx * ry).sum() / d) if d > 0 else float('nan')

def z2_score(smiles, spectra, min_ce=3, min_peaks=6, int_floor=0.0):
    """Spearman entre coste de ruptura y energia de aparicion del pico.
    OJO: int_floor debe ser 0 (o muy bajo). El umbral de Z-1 borra justamente
    los picos todavia ausentes a CE baja, que es lo que define la aparicion."""
    ces = sorted({round(float(sp['ce']), 1) for sp in spectra})
    if len(ces) < min_ce: return float('nan')
    acc = {}
    for sp in spectra:
        e = explain(smiles, sp['mz'], sp['it'], sp['prec'], sp['mode'], int_floor=int_floor)
        if e is None: continue
        mz, it, cost = e
        for m_, i_, c_ in zip(mz, it, cost):
            if not math.isfinite(c_): continue
            k = round(m_, 2)
            acc.setdefault(k, {'cost': c_, 'pts': []})['pts'].append((float(sp['ce']), float(i_)))
    rows = []
    for k, v in acc.items():
        pts = sorted(v['pts'])
        if len(pts) < min_ce: continue
        mx = max(p[1] for p in pts)
        onset = next((ce for ce, i_ in pts if i_ >= 0.05 * mx), None)
        if onset is None: continue
        rows.append((v['cost'], onset))
    if len(rows) < min_peaks: return float('nan')
    c = [r[0] for r in rows]; o = [r[1] for r in rows]
    if len(set(c)) < 2 or len(set(o)) < 2: return float('nan')
    r = _spearman(c, o)
    return float(r) if math.isfinite(r) else float('nan')
