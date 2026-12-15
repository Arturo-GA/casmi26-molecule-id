"""Funciones compartidas de MEDCHEM_SOURCE_20261206 (ver PROTOCOL.txt).

- V_NP: la tabla de 45 transformaciones de derive.py del motor base (se importa tal cual desde la copia local del paquete
  casmi de sigbench; run.py registra su sha256).
- V_MC: vocabulario nuevo de ediciones de quimica medicinal, fijado antes de medir. check_contracts.py prueba cada SMARTS
  sobre moleculas de juguete y compara la masa del producto con el delta de formula.
- ps_consensus y ps_modcos: copia literal del modulo publico vt_core.py (evidencia de espectro del padre de ishankarnick,
  notebook CASMI26 LB 0.512; la misma copia que usa la compuerta 0 de la linea A). No se cambia ninguna constante.
"""
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments' / 'sigbench_20261202' / 'data' / 'code'))
from casmi import derive as _derive  # noqa: E402

DERIVE_PATH = ROOT / 'experiments' / 'sigbench_20261202' / 'data' / 'code' / 'casmi' / 'derive.py'
MASS = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, S=31.97207100, F=18.99840322,
            Cl=34.96885268, Br=78.9183371, P=30.97376163, I=126.904473)

# ---------------------------------------------------------------------------------------------------------------------
# V_MC: nombre -> (SMARTS de reaccion, delta de formula). Grupos: halogenos y sustituyentes aromaticos (22),
# heteroatomos en anillos (16), homologacion y alquilos (7), ester/amida (4), OH/NH2 aromatico (2) = 51.
V_MC = {
    # halogenos en carbono aromatico
    'F_arom': ('[c;H1:1]>>[c:1]F', dict(F=1, H=-1)),
    'Cl_arom': ('[c;H1:1]>>[c:1]Cl', dict(Cl=1, H=-1)),
    'Br_arom': ('[c;H1:1]>>[c:1]Br', dict(Br=1, H=-1)),
    'F_to_Cl': ('[c:1]F>>[c:1]Cl', dict(F=-1, Cl=1)),
    'Cl_to_F': ('[c:1]Cl>>[c:1]F', dict(Cl=-1, F=1)),
    'Cl_to_Br': ('[c:1]Cl>>[c:1]Br', dict(Cl=-1, Br=1)),
    'Br_to_Cl': ('[c:1]Br>>[c:1]Cl', dict(Br=-1, Cl=1)),
    'F_to_Br': ('[c:1]F>>[c:1]Br', dict(F=-1, Br=1)),
    'Br_to_F': ('[c:1]Br>>[c:1]F', dict(Br=-1, F=1)),
    'de_F': ('[c:1]F>>[c:1]', dict(F=-1, H=1)),
    'de_Cl': ('[c:1]Cl>>[c:1]', dict(Cl=-1, H=1)),
    'de_Br': ('[c:1]Br>>[c:1]', dict(Br=-1, H=1)),
    # otros sustituyentes aromaticos (bioisosteros habituales)
    'CF3_arom': ('[c;H1:1]>>[c:1]C(F)(F)F', dict(C=1, F=3, H=-1)),
    'Me_to_CF3': ('[c:1][CH3]>>[c:1]C(F)(F)F', dict(F=3, H=-3)),
    'CF3_to_Me': ('[c:1]C(F)(F)F>>[c:1]C', dict(F=-3, H=3)),
    'Me_to_Cl': ('[c:1][CH3]>>[c:1]Cl', dict(C=-1, H=-3, Cl=1)),
    'Cl_to_Me': ('[c:1]Cl>>[c:1]C', dict(Cl=-1, C=1, H=3)),
    'OMe_to_Cl': ('[c:1][OX2][CH3]>>[c:1]Cl', dict(O=-1, C=-1, H=-3, Cl=1)),
    'Cl_to_OMe': ('[c:1]Cl>>[c:1]OC', dict(Cl=-1, O=1, C=1, H=3)),
    'OMe_to_F': ('[c:1][OX2][CH3]>>[c:1]F', dict(O=-1, C=-1, H=-3, F=1)),
    'F_to_OMe': ('[c:1]F>>[c:1]OC', dict(F=-1, O=1, C=1, H=3)),
    'CN_arom': ('[c;H1:1]>>[c:1]C#N', dict(C=1, N=1, H=-1)),
    # heteroatomos en anillos aromaticos
    'aza6': ('[c;H1;r6:1]>>[n:1]', dict(C=-1, H=-1, N=1)),
    'deaza6': ('[n;X2;r6;H0;+0:1]>>[cH1:1]', dict(N=-1, C=1, H=1)),
    'o_to_s5': ('[o:1]>>[s:1]', dict(O=-1, S=1)),
    's_to_o5': ('[s;X2:1]>>[o:1]', dict(S=-1, O=1)),
    'nH_to_o5': ('[nH1:1]>>[oH0:1]', dict(N=-1, H=-1, O=1)),
    'o_to_nH5': ('[o:1]>>[nH1:1]', dict(O=-1, N=1, H=1)),
    'nH_to_s5': ('[nH1:1]>>[sH0:1]', dict(N=-1, H=-1, S=1)),
    's_to_nH5': ('[s;X2:1]>>[nH1:1]', dict(S=-1, N=1, H=1)),
    # heteroatomos en anillos saturados (vecinos de carbono; sin crear enlaces N-O, O-O ni similares)
    'CH2_to_O_ring': ('[CH2;R;!$([CH2]~[!#6;!#1]):1]>>[OH0:1]', dict(C=-1, H=-2, O=1)),
    'O_to_CH2_ring': ('[OX2;R;$(O([#6;!$([#6]=[O,S,N])])[#6;!$([#6]=[O,S,N])]):1]>>[CH2:1]', dict(O=-1, C=1, H=2)),
    'CH2_to_NH_ring': ('[CH2;R;!$([CH2]~[!#6;!#1]):1]>>[NH1:1]', dict(C=-1, H=-1, N=1)),
    'NH_to_CH2_ring': ('[NX3;H1;R;$(N([CX4])[CX4]):1]>>[CH2:1]', dict(N=-1, C=1, H=1)),
    'CH2_to_S_ring': ('[CH2;R;!$([CH2]~[!#6;!#1]):1]>>[SH0:1]', dict(C=-1, H=-2, S=1)),
    'S_to_CH2_ring': ('[SX2;R;$(S([CX4])[CX4]):1]>>[CH2:1]', dict(S=-1, C=1, H=2)),
    'O_to_NH_ring': ('[OX2;R;$(O([CX4])[CX4]):1]>>[NH1:1]', dict(O=-1, N=1, H=1)),
    'NH_to_O_ring': ('[NX3;H1;R;$(N([CX4])[CX4]):1]>>[OH0:1]', dict(N=-1, H=-1, O=1)),
    # homologacion y alquilos
    'Me_to_Et_N': ('[N:1][CH3:2]>>[N:1][CH2:2]C', dict(C=1, H=2)),
    'Me_to_Et_O': ('[O:1][CH3:2]>>[O:1][CH2:2]C', dict(C=1, H=2)),
    'Me_to_Et_C': ('[#6:1][CH3:2]>>[#6:1][CH2:2]C', dict(C=1, H=2)),
    'Et_to_Me_N': ('[N:1][CH2:2][CH3]>>[N:1][CH3:2]', dict(C=-1, H=-2)),
    'Et_to_Me_O': ('[O:1][CH2:2][CH3]>>[O:1][CH3:2]', dict(C=-1, H=-2)),
    'Et_to_Me_C': ('[#6:1][CH2:2][CH3]>>[#6:1][CH3:2]', dict(C=-1, H=-2)),
    'NH_to_NEt': ('[NX3;H1,H2;!$(N[#6]=[O,S,N]):1]>>[N:1]CC', dict(C=2, H=4)),
    # ester / amida
    'ester_to_amide': ('[C:1](=[O:4])[OX2;H0:2][#6:3]>>[C:1](=[O:4])[NH1:2][#6:3]', dict(O=-1, N=1, H=1)),
    'amide_to_ester': ('[C:1](=[O:4])[NX3;H1:2][#6:3]>>[C:1](=[O:4])[OH0:2][#6:3]', dict(N=-1, H=-1, O=1)),
    'acid_to_amide': ('[C:1](=[O:3])[OX2H1]>>[C:1](=[O:3])N', dict(O=-1, N=1, H=1)),
    'amide_to_acid': ('[C:1](=[O:3])[NX3H2]>>[C:1](=[O:3])O', dict(N=-1, H=-1, O=1)),
    # OH / NH2 aromatico
    'OH_to_NH2_arom': ('[c:1][OX2H1]>>[c:1]N', dict(O=-1, N=1, H=1)),
    'NH2_to_OH_arom': ('[c:1][NX3H2]>>[c:1]O', dict(N=-1, H=-1, O=1)),
}
V_NP = dict(_derive._TRANSFORMS)
VOCABS = {'NP': V_NP, 'MC': V_MC}


def delta_mass(d):
    return float(sum(MASS[e] * n for e, n in d.items()))


DELTAS = {v: {n: delta_mass(t[1]) for n, t in tab.items()} for v, tab in VOCABS.items()}
_RXN = {}


def rxn(vocab, name):
    k = (vocab, name)
    if k not in _RXN:
        _RXN[k] = AllChem.ReactionFromSmarts(VOCABS[vocab][name][0])
    return _RXN[k]


def apply_transform(mol, vocab, name, max_products=64):
    """Productos saneados (SMILES canonico) de una aplicacion de la transformacion; igual que derive.apply_transform."""
    out, seen = [], set()
    try:
        prods = rxn(vocab, name).RunReactants((mol,))
    except Exception:
        return out
    for p in prods:
        m = p[0]
        try:
            Chem.SanitizeMol(m)
            s = Chem.MolToSmiles(m)
            if '.' in s:
                continue
            m2 = Chem.MolFromSmiles(s)
            if m2 is None:
                continue
            s = Chem.MolToSmiles(m2)
        except Exception:
            continue
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
        if len(out) >= max_products:
            break
    return out


def exact_mass(smiles):
    m = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcExactMolWt(m) if m is not None else None


def raw_key(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    ik = Chem.MolToInchiKey(m)
    return ik[:14] if ik else None


# ---------------------------------------------------------------------------------------------------------------------
# Copia literal de vt_core.py (ishankarnick), igual que experiments/parent_evidence_g0_20261205/lib.py
PS_ADD = ('[M+H]+', '[M-H]-'); PS_TOL = 0.02; PS_TOPK = 60
PS_MINM = 4
PS_ROWS = 6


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
    """greedy modified cosine of two consensus spectra -> (score, matched peaks)"""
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


# ---------------------------------------------------------------------------------------------------------------------
def expected_rr(scores, target_idx, k=25):
    """Rango reciproco esperado del objetivo con empates al azar, truncado en k (0 si su rango queda fuera)."""
    s = scores[target_idx]
    better = int(np.sum(scores > s)); ties = int(np.sum(scores == s))
    ranks = np.arange(better + 1, better + ties + 1)
    return float(np.mean(np.where(ranks <= k, 1.0 / ranks, 0.0))), better + 1, ties
