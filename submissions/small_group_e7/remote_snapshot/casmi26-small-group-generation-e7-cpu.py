#!/usr/bin/env python
"""
CASMI 2026 - Molecule ID from Mass Spectra
Pipeline de recuperacion (retrieval) + propagacion de analogos. Solo CPU.

Idea general
------------
La metrica (MRR@25 sobre InChIKey14) premia ORDENAR una lista de moleculas reales,
no generar SMILES nuevos. Por eso el pipeline es:

  1. Ventana de masa neutra (+-10 ppm) sobre un pool de estructuras
     (estructuras de train + COCONUT) -> lista corta de candidatos.
  2. Busqueda espectral en la libreria de train con desplazamiento de masa
     (mass-shifted similarity) -> "analogos" del espectro consulta.
  3. Propagacion: score(c) = max_a sim(a)^p * Tanimoto(fp_c, fp_a).
     Si la molecula esta en la libreria aparece como analogo con shift 0 y
     Tanimoto 1.0, de modo que el mismo mecanismo resuelve Clase 1 y Clase 2.
  4. Se emiten las 25 mejores estructuras por molecule_id.

Todo corre en CPU (numba paralelo + RDKit). Sin internet: RDKit se instala de un
wheel adjunto y COCONUT viene de un dataset publico adjunto.
"""

import os
import sys
import glob
import time
import math
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# Configuracion
# --------------------------------------------------------------------------------------
class CFG:
    # --- generacion de candidatos ---
    PPM_WIN = 10.0        # ventana de masa neutra para candidatos
    PPM_FALLBACK = 30.0   # solo si la ventana estrecha queda vacia

    # --- limpieza de espectros ---
    INT_FLOOR = 0.002     # descartar picos por debajo de 0.2% del pico base
    MAX_PEAKS = 256       # quedarse con los N picos mas intensos
    MZ_TOL = 0.01         # tolerancia (Da) al alinear dos picos
    INT_POWER = 1.0       # transformacion de intensidad antes de la similitud
    ENT_WEIGHT = True     # ponderacion por entropia (Li et al. 2021)

    # --- propagacion de analogos ---
    ANALOG_WIN = 200.0    # ventana +- Da para el desplazamiento de masa
    N_ANALOG = 80         # analogos retenidos por molecula
    SIM_POWER = 3.0       # exponente p en sim^p * Tanimoto

    # --- combinacion final ---
    DIRECT_HI = 0.60      # un hit directo por encima de esto se ancla al top

    # --- huellas moleculares ---
    FP_RADIUS = 2
    FP_BITS = 2048

    TOPN = 25             # la metrica permite 25 intentos
    USE_COCONUT = True    # ampliar el pool con COCONUT (dataset publico adjunto)
    LIB_LIMIT = None      # limitar espectros de libreria (solo para pruebas rapidas)
    MAX_QUERIES = None    # limitar moleculas de test (solo para pruebas rapidas)


# --------------------------------------------------------------------------------------
# Rutas y dependencias
# --------------------------------------------------------------------------------------
def find_file(name, roots=("/kaggle/input", os.environ.get("CASMI_DATA", "data"))):
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        hits = glob.glob(os.path.join(root, "**", name), recursive=True)
        if hits:
            return sorted(hits, key=len)[0]
    raise FileNotFoundError(name)


def ensure_rdkit():
    import importlib.metadata
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    try:
        current=importlib.metadata.version('rdkit')
    except importlib.metadata.PackageNotFoundError:
        current=None
    if current not in ['2026.3.3','2026.03.3']:
        supported=set(sys_tags());compatible=[]
        for wheel in glob.glob('/kaggle/input/**/rdkit-*.whl',recursive=True):
            try:
                name,version,build,tags=parse_wheel_filename(os.path.basename(wheel))
                if str(version)=='2026.3.3' and supported.intersection(tags):compatible.append(wheel)
            except Exception:pass
        if not compatible:raise RuntimeError('No compatible offline RDKit2026.3.3 wheel for '+sys.version)
        target='/kaggle/working/rdkit_runtime'
        subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--target',target,sorted(compatible)[0]],check=True)
        sys.path.insert(0,target)
    import rdkit
    if rdkit.__version__!='2026.03.3':raise RuntimeError('Unexpected RDKit '+rdkit.__version__)
    log('RDKit verified '+rdkit.__version__+'; Python '+sys.version.split()[0])
    return True


# --------------------------------------------------------------------------------------
# Quimica de aductos: m/z medido -> masa neutra monoisotopica
# --------------------------------------------------------------------------------------
MASS = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, P=30.97376163,
            S=31.97207100, F=18.99840322, Cl=34.96885268, Br=78.9183371, I=126.904473,
            Na=22.9897692809, K=38.96370668, Si=27.9769265325, B=11.0093054, Se=79.9165213)
E_MASS = 0.00054857990
PROTON = MASS["H"] - E_MASS
H2O = 2 * MASS["H"] + MASS["O"]
NH3 = MASS["N"] + 3 * MASS["H"]
NH4 = MASS["N"] + 4 * MASS["H"]
FORMATE = MASS["C"] + 2 * MASS["H"] + 2 * MASS["O"]
ACETATE = 2 * MASS["C"] + 4 * MASS["H"] + 2 * MASS["O"]
MEOH = MASS["C"] + 4 * MASS["H"] + MASS["O"]
ACN = 2 * MASS["C"] + 3 * MASS["H"] + MASS["N"]

# adducto -> (n_moleculas, carga, delta de masa)   neutra = (mz * z - delta) / n
ADDUCTS = {
    # positivos (los 10 del test estan incluidos)
    "[M+H]+": (1, 1, PROTON),
    "[M+NH4]+": (1, 1, NH4 - E_MASS),
    "[M+Na]+": (1, 1, MASS["Na"] - E_MASS),
    "[M+K]+": (1, 1, MASS["K"] - E_MASS),
    "[M-H2O+H]+": (1, 1, PROTON - H2O),
    "[M-2H2O+H]+": (1, 1, PROTON - 2 * H2O),
    "[M-NH3+H]+": (1, 1, PROTON - NH3),
    "[M+CH3OH+H]+": (1, 1, PROTON + MEOH),
    "[M+CH3CN+H]+": (1, 1, PROTON + ACN),
    "[M]+": (1, 1, -E_MASS),
    "[M+2H]2+": (1, 2, 2 * PROTON),
    "[2M+H]+": (2, 1, PROTON),
    "[2M+Na]+": (2, 1, MASS["Na"] - E_MASS),
    "[2M+NH4]+": (2, 1, NH4 - E_MASS),
    "[2M+K]+": (2, 1, MASS["K"] - E_MASS),
    "[3M+H]+": (3, 1, PROTON),
    # negativos
    "[M-H]-": (1, 1, -PROTON),
    "[M-H2O-H]-": (1, 1, -PROTON - H2O),
    "[M+CH2O2-H]-": (1, 1, FORMATE - PROTON),
    "[M+C2H4O2-H]-": (1, 1, ACETATE - PROTON),
    "[M+Cl]-": (1, 1, MASS["Cl"] + E_MASS),
    "[M]-": (1, 1, E_MASS),
    "[M-2H]-": (1, 2, -2 * PROTON),
    "[M+Na-2H]-": (1, 1, MASS["Na"] - 2 * PROTON),
    "[2M-H]-": (2, 1, -PROTON),
    "[2M+CH2O2-H]-": (2, 1, FORMATE - PROTON),
    "[3M-H]-": (3, 1, -PROTON),
}


def neutral_mass(mz, adduct):
    """m/z -> masa neutra. NaN si el aducto no esta en la tabla."""
    mz = np.asarray(mz, dtype=np.float64)
    ad = np.asarray(adduct, dtype=object)
    out = np.full(len(mz), np.nan)
    for name, (n, z, delta) in ADDUCTS.items():
        m = ad == name
        if m.any():
            out[m] = (mz[m] * z - delta) / n
    return out


# --------------------------------------------------------------------------------------
# Nucleos numericos (numba): limpieza de espectros y similitud de entropia
# --------------------------------------------------------------------------------------
os.environ.setdefault("NUMBA_CACHE_DIR", "/kaggle/working/.numba_cache"
                      if os.path.isdir("/kaggle/working") else ".numba_cache")
from numba import njit, prange  # noqa: E402


@njit(cache=True)
def _prep_one(mz, it, a, b, floor, topk, power, ent_weight):
    """Limpia un espectro: piso de intensidad, top-k picos, normalizacion y
    ponderacion por entropia. Devuelve (mzs, pesos) ordenados por m/z."""
    n = b - a
    if n <= 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = 0.0
    for j in range(a, b):
        if it[j] > mx:
            mx = it[j]
    if mx <= 0.0:
        return np.empty(0, np.float32), np.empty(0, np.float32)

    thr = floor * mx
    c = 0
    for j in range(a, b):
        if it[j] >= thr:
            c += 1
    if c == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)

    idx = np.empty(c, np.int64)
    k = 0
    for j in range(a, b):
        if it[j] >= thr:
            idx[k] = j
            k += 1

    if c > topk:  # quedarse con los topk mas intensos
        vals = np.empty(c, np.float32)
        for i in range(c):
            vals[i] = it[idx[i]]
        order = np.argsort(vals)[c - topk:]
        sel = np.empty(topk, np.int64)
        for i in range(topk):
            sel[i] = idx[order[i]]
        idx = sel
        c = topk

    # ordenar por m/z (la similitud recorre ambos espectros en paralelo)
    mzs_sel = np.empty(c, np.float32)
    for i in range(c):
        mzs_sel[i] = mz[idx[i]]
    order = np.argsort(mzs_sel)

    out_mz = np.empty(c, np.float32)
    out_w = np.empty(c, np.float32)
    s = 0.0
    for i in range(c):
        j = idx[order[i]]
        out_mz[i] = mz[j]
        v = it[j] ** power
        out_w[i] = v
        s += v
    if s <= 0.0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    for i in range(c):
        out_w[i] /= s

    if ent_weight:
        # Li et al. 2021: los espectros de baja entropia se "aplanan" antes de comparar
        S = 0.0
        for i in range(c):
            if out_w[i] > 0.0:
                S -= out_w[i] * np.log(out_w[i])
        if S < 3.0:
            w = 0.25 + 0.25 * S
            s2 = 0.0
            for i in range(c):
                out_w[i] = out_w[i] ** w
                s2 += out_w[i]
            if s2 > 0.0:
                for i in range(c):
                    out_w[i] /= s2
    return out_mz, out_w


@njit(cache=True, parallel=True)
def clean_library(off, mz, it, floor, topk, power, ent_weight):
    """Limpia toda la libreria una sola vez y la devuelve en formato CSR."""
    n = off.shape[0] - 1
    counts = np.zeros(n, np.int64)
    for i in prange(n):
        m, w = _prep_one(mz, it, off[i], off[i + 1], floor, topk, power, ent_weight)
        counts[i] = m.shape[0]

    new_off = np.zeros(n + 1, np.int64)
    for i in range(n):
        new_off[i + 1] = new_off[i] + counts[i]
    total = new_off[n]

    out_mz = np.empty(total, np.float32)
    out_w = np.empty(total, np.float32)
    for i in prange(n):
        if counts[i] == 0:
            continue
        m, w = _prep_one(mz, it, off[i], off[i + 1], floor, topk, power, ent_weight)
        p = new_off[i]
        for j in range(m.shape[0]):
            out_mz[p + j] = m[j]
            out_w[p + j] = w[j]
    return new_off, out_mz, out_w


@njit(cache=True, fastmath=True)
def entropy_sim(qmz, qw, cmz, cw, tol):
    """Similitud de entropia espectral (Li et al. 2021). 1.0 = identicos."""
    n = qmz.shape[0]
    m = cmz.shape[0]
    if n == 0 or m == 0:
        return 0.0
    SA = 0.0
    for x in range(n):
        if qw[x] > 0.0:
            SA -= qw[x] * np.log(qw[x])
    SB = 0.0
    for x in range(m):
        if cw[x] > 0.0:
            SB -= cw[x] * np.log(cw[x])

    buf = np.empty(n + m, np.float64)
    i = 0
    j = 0
    b = 0
    while i < n and j < m:
        d = qmz[i] - cmz[j]
        if d < -tol:
            buf[b] = qw[i]; i += 1; b += 1
        elif d > tol:
            buf[b] = cw[j]; j += 1; b += 1
        else:
            buf[b] = qw[i] + cw[j]; i += 1; j += 1; b += 1
    while i < n:
        buf[b] = qw[i]; i += 1; b += 1
    while j < m:
        buf[b] = cw[j]; j += 1; b += 1

    tot = 0.0
    for x in range(b):
        tot += buf[x]
    if tot <= 0.0:
        return 0.0
    SAB = 0.0
    for x in range(b):
        v = buf[x] / tot
        if v > 0.0:
            SAB -= v * np.log(v)
    return 1.0 - (2.0 * SAB - SA - SB) / np.log(4.0)


@njit(cache=True, fastmath=True)
def _shifted_sim(qmz, qw, cmz, cw, tol, shift):
    """max(similitud directa, similitud con la libreria desplazada en `shift` Da).

    Dos moleculas que comparten esqueleto y difieren en un sustituyente producen
    en gran parte los mismos fragmentos, desplazados por la diferencia de masa.
    """
    a = entropy_sim(qmz, qw, cmz, cw, tol)
    if -0.001 < shift < 0.001:
        return a
    shifted = np.empty(cmz.shape[0], np.float32)
    for i in range(cmz.shape[0]):
        shifted[i] = cmz[i] + shift
    b = entropy_sim(qmz, qw, shifted, cw, tol)
    return a if a > b else b


@njit(cache=True, parallel=True, fastmath=True)
def search_window(qmz, qw, lo, hi, off, lmz, lw, tol):
    """Similitud directa contra las filas [lo, hi) de la libreria."""
    out = np.zeros(hi - lo, np.float32)
    for k in prange(hi - lo):
        i = lo + k
        out[k] = entropy_sim(qmz, qw, lmz[off[i]:off[i + 1]], lw[off[i]:off[i + 1]], tol)
    return out


@njit(cache=True, parallel=True, fastmath=True)
def search_shifted(qmz, qw, lo, hi, off, lmz, lw, tol, lib_mass, q_mass):
    """Similitud con desplazamiento de masa contra las filas [lo, hi)."""
    out = np.zeros(hi - lo, np.float32)
    for k in prange(hi - lo):
        i = lo + k
        shift = q_mass - lib_mass[i]
        out[k] = _shifted_sim(qmz, qw, lmz[off[i]:off[i + 1]], lw[off[i]:off[i + 1]],
                              tol, shift)
    return out


@njit(cache=True)
def merge_peaks(mzs, ws, tol):
    """Une varios espectros de una misma molecula: ordena, colapsa picos a <tol
    quedandose con el mas intenso y renormaliza."""
    order = np.argsort(mzs)
    mz = mzs[order]
    w = ws[order]
    n = mz.shape[0]
    if n == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    out_mz = np.empty(n, np.float32)
    out_w = np.empty(n, np.float32)
    k = 0
    out_mz[0] = mz[0]
    out_w[0] = w[0]
    for i in range(1, n):
        if mz[i] - out_mz[k] <= tol:
            if w[i] > out_w[k]:
                out_mz[k] = mz[i]
                out_w[k] = w[i]
        else:
            k += 1
            out_mz[k] = mz[i]
            out_w[k] = w[i]
    k += 1
    res_mz = out_mz[:k].copy()
    res_w = out_w[:k].copy()
    s = 0.0
    for i in range(k):
        s += res_w[i]
    if s > 0.0:
        for i in range(k):
            res_w[i] /= s
    return res_mz, res_w


# --------------------------------------------------------------------------------------
# Carga de datos
# --------------------------------------------------------------------------------------
def _list_col(table, name):
    """Columna de listas -> (offsets, valores planos)."""
    col = table.column(name).combine_chunks()
    if isinstance(col, pa.ChunkedArray):
        col = col.chunk(0)
    off = col.offsets.to_numpy().astype(np.int64)
    vals = col.values.to_numpy(zero_copy_only=False)
    return off, vals


def load_library(path, limit=None):
    """Libreria de referencia: espectros de train ordenados por masa neutra."""
    cols = ["inchikey14", "normalized_smiles", "adduct", "precursor_mz",
            "ms2_mzs", "ms2_normalized_intensities"]
    table = pq.read_table(path, columns=cols)
    if limit is not None:
        table = table.slice(0, limit)
    log(f"train.parquet leido: {table.num_rows:,} espectros")

    off, mz = _list_col(table, "ms2_mzs")
    _, it = _list_col(table, "ms2_normalized_intensities")
    mz = mz.astype(np.float32)
    it = it.astype(np.float32)

    prec = table.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64)
    add = np.asarray(table.column("adduct").cast(pa.string()).to_pylist(), dtype=object)
    key = np.asarray(table.column("inchikey14").cast(pa.string()).to_pylist(), dtype=object)
    smi = np.asarray(table.column("normalized_smiles").cast(pa.string()).to_pylist(), dtype=object)
    del table

    nm = neutral_mass(prec, add)
    ok = np.isfinite(nm) & (np.diff(off) > 0)
    log(f"espectros con aducto reconocido y >=1 pico: {ok.sum():,} "
        f"({100 * ok.mean():.1f}%)")

    order = np.argsort(np.where(ok, nm, np.inf), kind="mergesort")
    order = order[ok[order]]

    # reconstruir CSR solo con las filas validas, ya ordenadas por masa
    lengths = (off[1:] - off[:-1])[order]
    new_off = np.zeros(len(order) + 1, np.int64)
    np.cumsum(lengths, out=new_off[1:])
    sel_mz = np.empty(new_off[-1], np.float32)
    sel_it = np.empty(new_off[-1], np.float32)
    for dst, src in enumerate(order):
        a, b = off[src], off[src + 1]
        p = new_off[dst]
        sel_mz[p:p + (b - a)] = mz[a:b]
        sel_it[p:p + (b - a)] = it[a:b]
    del mz, it

    log("limpiando espectros de libreria...")
    lib_off, lib_mz, lib_w = clean_library(new_off, sel_mz, sel_it, CFG.INT_FLOOR,
                                           CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT)
    lib = dict(off=lib_off, mz=lib_mz, w=lib_w, mass=nm[order].astype(np.float64),
               key=key[order], smiles=smi[order])
    log(f"libreria lista: {len(order):,} espectros, {lib_mz.shape[0]:,} picos")
    return lib


def build_pool(lib, coconut_path=None):
    """Pool de estructuras candidatas: las de train + COCONUT, ordenadas por masa."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog("rdApp.*")

    keys, smiles, masses = [], [], []
    seen = {}

    # 1) estructuras de la libreria de train (SMILES ya estandarizado por el host)
    uniq_idx = {}
    for i, k in enumerate(lib["key"]):
        if k not in uniq_idx:
            uniq_idx[k] = i
    log(f"estructuras unicas en train: {len(uniq_idx):,}")
    for k, i in uniq_idx.items():
        smi = lib["smiles"][i]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        seen[k] = len(keys)
        keys.append(k)
        smiles.append(smi)
        masses.append(ExactMolWt(mol))
    log(f"masas exactas calculadas para {len(keys):,} estructuras de train")

    # 2) COCONUT (dataset publico adjunto): amplia la cobertura de Clase 2
    if coconut_path:
        df = pd.read_parquet(coconut_path, columns=["canonical_smiles", "exact_mass", "inchikey"])
        df = df.dropna(subset=["canonical_smiles", "exact_mass", "inchikey"])
        k14 = df["inchikey"].str.slice(0, 14).to_numpy()
        smi_arr = df["canonical_smiles"].to_numpy()
        mass_arr = df["exact_mass"].to_numpy(dtype=np.float64)
        added = 0
        for k, s, m in zip(k14, smi_arr, mass_arr):
            if k in seen:
                continue
            seen[k] = len(keys)
            keys.append(k)
            smiles.append(s)
            masses.append(m)
            added += 1
        log(f"COCONUT: +{added:,} estructuras nuevas")

    keys = np.asarray(keys, dtype=object)
    smiles = np.asarray(smiles, dtype=object)
    masses = np.asarray(masses, dtype=np.float64)
    order = np.argsort(masses)
    pool = dict(key=keys[order], smiles=smiles[order], mass=masses[order])
    pool["index"] = {k: i for i, k in enumerate(pool["key"])}
    log(f"pool final: {len(pool['key']):,} estructuras "
        f"({pool['mass'].min():.1f} - {pool['mass'].max():.1f} Da)")
    return pool


def load_queries(path):
    """Espectros de test agrupados por molecule_id (uno o varios por molecula)."""
    table = pq.read_table(path, columns=["molecule_id", "adduct", "precursor_mz",
                                         "ms2_mzs", "ms2_normalized_intensities"])
    off, mz = _list_col(table, "ms2_mzs")
    _, it = _list_col(table, "ms2_normalized_intensities")
    mz = mz.astype(np.float32)
    it = it.astype(np.float32)
    mol = np.asarray(table.column("molecule_id").cast(pa.string()).to_pylist(), dtype=object)
    add = np.asarray(table.column("adduct").cast(pa.string()).to_pylist(), dtype=object)
    prec = table.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64)
    nm = neutral_mass(prec, add)

    queries = {}
    for i in range(len(mol)):
        queries.setdefault(mol[i], []).append(i)

    out = []
    for mid, rows in queries.items():
        mzs, ws, masses = [], [], []
        for i in rows:
            m, w = _prep_one(mz, it, off[i], off[i + 1], CFG.INT_FLOOR, CFG.MAX_PEAKS,
                             CFG.INT_POWER, CFG.ENT_WEIGHT)
            if m.shape[0] == 0:
                continue
            mzs.append(m)
            ws.append(w)
            if np.isfinite(nm[i]):
                masses.append(nm[i])
        if mzs:
            qmz, qw = merge_peaks(np.concatenate(mzs), np.concatenate(ws), CFG.MZ_TOL)
        else:
            qmz = np.empty(0, np.float32)
            qw = np.empty(0, np.float32)
        if masses:
            qmass = float(np.median(masses))
        else:  # aducto desconocido: asumir [M+H]+
            qmass = float(np.median(prec[rows]) - PROTON)
        out.append(dict(molecule_id=mid, mz=qmz, w=qw, mass=qmass, n_spectra=len(rows)))
    log(f"test: {len(mol):,} espectros -> {len(out):,} moleculas "
        f"(mediana {np.median([q['n_spectra'] for q in out]):.0f} espectros/molecula)")
    return out


# --------------------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------------------
class FPCache:
    """Huellas Morgan calculadas bajo demanda (solo para candidatos y analogos)."""

    def __init__(self, pool):
        from rdkit.Chem import rdFingerprintGenerator
        self.pool = pool
        self.gen = rdFingerprintGenerator.GetMorganGenerator(radius=CFG.FP_RADIUS,
                                                             fpSize=CFG.FP_BITS)
        self.cache = {}

    def get(self, idx):
        if idx in self.cache:
            return self.cache[idx]
        from rdkit import Chem
        mol = Chem.MolFromSmiles(self.pool["smiles"][idx])
        fp = self.gen.GetFingerprint(mol) if mol is not None else None
        self.cache[idx] = fp
        return fp


def mass_window(sorted_mass, center, tol):
    lo = int(np.searchsorted(sorted_mass, center - tol, side="left"))
    hi = int(np.searchsorted(sorted_mass, center + tol, side="right"))
    return lo, hi


def rank_query(q, lib, pool, fps):
    """Ordena el pool para una molecula. Devuelve (indices del pool, diagnostico)."""
    from rdkit import DataStructs

    qm = q["mass"]
    diag = dict(molecule_id=q["molecule_id"], mass=qm, n_peaks=int(q["mz"].shape[0]),
                n_spectra=q["n_spectra"])

    # --- candidatos por masa neutra ---
    tol = qm * CFG.PPM_WIN * 1e-6
    lo, hi = mass_window(pool["mass"], qm, tol)
    if hi - lo == 0:
        tol = qm * CFG.PPM_FALLBACK * 1e-6
        lo, hi = mass_window(pool["mass"], qm, tol)
    if hi - lo == 0:  # ultimo recurso: los mas cercanos en masa
        c = int(np.searchsorted(pool["mass"], qm))
        lo, hi = max(0, c - CFG.TOPN), min(len(pool["mass"]), c + CFG.TOPN)
    cands = np.arange(lo, hi)
    diag["n_candidates"] = len(cands)

    if q["mz"].shape[0] == 0:  # sin picos: solo queda ordenar por cercania de masa
        order = np.argsort(np.abs(pool["mass"][cands] - qm))
        diag.update(best_direct=0.0, best_analog=0.0, n_analogs=0)
        return [int(i) for i in cands[order][:CFG.TOPN]], diag

    # --- busqueda espectral con desplazamiento de masa ---
    alo, ahi = mass_window(lib["mass"], qm, CFG.ANALOG_WIN)
    sims = search_shifted(q["mz"], q["w"], alo, ahi, lib["off"], lib["mz"], lib["w"],
                          CFG.MZ_TOL, lib["mass"], qm)

    n_keep = min(len(sims), CFG.N_ANALOG * 20)
    if 0 < n_keep < len(sims):
        top = np.argpartition(-sims, n_keep - 1)[:n_keep]
    else:
        top = np.arange(len(sims))

    best_per_struct = {}
    for k in top:
        s = float(sims[k])
        if s <= 0.0:
            continue
        key = lib["key"][alo + k]
        if s > best_per_struct.get(key, 0.0):
            best_per_struct[key] = s
    analogs = sorted(best_per_struct.items(), key=lambda kv: -kv[1])[:CFG.N_ANALOG]
    diag["n_analogs"] = len(analogs)
    diag["best_analog"] = analogs[0][1] if analogs else 0.0
    diag["_analogs"] = analogs[:25]

    # --- hits directos: espectros de la misma masa neutra que la consulta ---
    dlo, dhi = mass_window(lib["mass"], qm, tol)
    direct = {}
    for i in range(dlo, dhi):
        k = i - alo
        if 0 <= k < len(sims):
            key = lib["key"][i]
            s = float(sims[k])
            if s > direct.get(key, 0.0):
                direct[key] = s
    diag["best_direct"] = max(direct.values()) if direct else 0.0

    # --- propagacion: score(c) = max_a sim(a)^p * Tanimoto(fp_c, fp_a) ---
    cand_fps, cand_ok = [], []
    for c in cands:
        fp = fps.get(int(c))
        if fp is not None:
            cand_fps.append(fp)
            cand_ok.append(int(c))
    scores = np.zeros(len(cand_ok), dtype=np.float64)
    if cand_fps:
        for key, sim in analogs:
            idx = pool["index"].get(key)
            if idx is None:
                continue
            fp_a = fps.get(idx)
            if fp_a is None:
                continue
            t = np.asarray(DataStructs.BulkTanimotoSimilarity(fp_a, cand_fps))
            np.maximum(scores, (sim ** CFG.SIM_POWER) * t, out=scores)

    ranked = [cand_ok[i] for i in np.argsort(-scores)]

    # --- anclaje: un hit directo fuerte es casi con seguridad la respuesta ---
    anchors = []
    for key, sim in sorted(direct.items(), key=lambda kv: -kv[1]):
        if sim < CFG.DIRECT_HI:
            break
        idx = pool["index"].get(key)
        if idx is not None:
            anchors.append(idx)
    if anchors:
        anchor_set = set(anchors)
        ranked = anchors + [i for i in ranked if i not in anchor_set]

    # --- completar hasta TOPN con lo mas cercano en masa (no hay penalizacion) ---
    if len(ranked) < CFG.TOPN:
        c = int(np.searchsorted(pool["mass"], qm))
        a, b = max(0, c - 200), min(len(pool["mass"]), c + 200)
        near = np.argsort(np.abs(pool["mass"][a:b] - qm)) + a
        have = set(ranked)
        for i in near:
            if len(ranked) >= CFG.TOPN:
                break
            if int(i) not in have:
                ranked.append(int(i))
                have.add(int(i))
    return ranked[:CFG.TOPN], diag


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    if not ensure_rdkit():
        raise SystemExit("RDKit no disponible: adjunta el dataset con el wheel offline")

    test_path = find_file("test.parquet")
    comp_dir = os.path.dirname(test_path)
    train_path = os.path.join(comp_dir, "train.parquet")
    sample_path = os.path.join(comp_dir, "sample_submission.csv")
    log(f"competencia en {comp_dir}: {sorted(os.listdir(comp_dir))}")

    coconut_path = None
    if CFG.USE_COCONUT:
        try:
            coconut_path = find_file("coconut_structures.parquet")
            log(f"COCONUT: {coconut_path}")
        except FileNotFoundError:
            log("COCONUT no adjunto: el pool sera solo de estructuras de train")

    lib = load_library(train_path, CFG.LIB_LIMIT)
    pool = build_pool(lib, coconut_path)
    queries = load_queries(test_path)
    if CFG.MAX_QUERIES:
        queries = queries[:CFG.MAX_QUERIES]

    fps = FPCache(pool)
    preds, diags, control_preds = {}, [], {}
    generator = SmallGroupGenerator(SMALL_GROUP_CATALOG)
    t_loop = time.time()
    for n, q in enumerate(queries, 1):
        ranked, diag = rank_query(q, lib, pool, fps)
        baseline = [str(pool["smiles"][i]) for i in ranked]
        control_preds[q["molecule_id"]] = ";".join(baseline)
        analogs = diag.pop("_analogs", [])
        augmented, generation_diag = generator.augment(q["mass"], baseline, analogs, pool, diag.get("best_direct",0))
        diag.update(generation_diag)
        preds[q["molecule_id"]] = ";".join(augmented)
        diags.append(diag)
        if n % 25 == 0 or n == len(queries):
            per = (time.time() - t_loop) / n
            log(f"{n}/{len(queries)} moleculas ({per:.1f}s c/u, "
                f"restan ~{(len(queries) - n) * per / 60:.1f} min)")

    out_dir = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
    sub = pd.read_csv(sample_path)
    nearest = np.argsort(np.abs(pool["mass"] - 348.0))[:CFG.TOPN]  # masa mediana del test
    fallback = ";".join(str(pool["smiles"][i]) for i in nearest)
    sub["smiles"] = [preds.get(m, fallback) for m in sub["molecule_id"]]
    validate_submission(sub, pd.read_csv(sample_path))
    sub.to_csv(os.path.join(out_dir, "submission.csv"), index=False)
    control_sub = sub.copy()
    control_sub["smiles"] = [control_preds.get(m, fallback) for m in control_sub["molecule_id"]]
    validate_submission(control_sub, pd.read_csv(sample_path))
    control_sub.to_csv(os.path.join(out_dir, "submission_control.csv"), index=False)
    log(f"submission.csv escrito: {len(sub):,} filas, "
        f"{sum(m not in preds for m in sub['molecule_id'])} con fallback")

    d = pd.DataFrame(diags)
    d.to_csv(os.path.join(out_dir, "diagnostics.csv"), index=False)
    log("--- diagnostico ---")
    log(f"candidatos por molecula: mediana {d.n_candidates.median():.0f}, "
        f"min {d.n_candidates.min()}, max {d.n_candidates.max()}")
    log(f"similitud directa: mediana {d.best_direct.median():.3f}, "
        f">={CFG.DIRECT_HI} en {(d.best_direct >= CFG.DIRECT_HI).mean() * 100:.1f}% de moleculas")
    log(f"similitud de analogo: mediana {d.best_analog.median():.3f}")
    log(f"tiempo total: {(time.time() - T0) / 60:.1f} min")




"""Small single-attachment changes; imports RDKit only after offline setup."""
import functools
import math
import numpy as np

def decompose_groups(smiles,virtual_h=True):
    from rdkit import Chem
    m=Chem.MolFromSmiles(smiles)
    if m is None or len(Chem.GetMolFrags(m))!=1 or not 8<=m.GetNumAtoms()<=80 or any(a.GetFormalCharge()!=0 or a.GetAtomicNum()<=1 for a in m.GetAtoms()):return []
    Chem.RemoveStereochemistry(m);n=m.GetNumAtoms();out=set()
    for b in m.GetBonds():
        if b.GetBondType()!=Chem.BondType.SINGLE or b.IsInRing():continue
        try:
            parts=Chem.GetMolFrags(Chem.FragmentOnBonds(m,[b.GetIdx()],addDummies=True,dummyLabels=[(0,0)]),asMols=True,sanitizeFrags=True)
            if len(parts)!=2:continue
            for core,group in [parts,parts[::-1]]:
                nc=sum(a.GetAtomicNum()>1 for a in core.GetAtoms());ng=sum(a.GetAtomicNum()>1 for a in group.GetAtoms())
                if nc>=8 and nc/n>=.7 and 1<=ng<=4:
                    out.add((Chem.MolToSmiles(core),Chem.MolToSmiles(group),nc,ng))
        except Exception:pass
    if virtual_h:
        expanded=Chem.AddHs(m)
        for a in m.GetAtoms():
            hs=[v.GetIdx() for v in expanded.GetAtomWithIdx(a.GetIdx()).GetNeighbors() if v.GetAtomicNum()==1]
            if not hs:continue
            try:
                rw=Chem.RWMol(expanded);rw.ReplaceAtom(hs[0],Chem.Atom(0));core=Chem.RemoveHs(rw.GetMol());Chem.SanitizeMol(core)
                out.add((Chem.MolToSmiles(core),'*[H]',n,0))
            except Exception:pass
    return sorted(out)

def join_group(core_smiles,group_smiles):
    from rdkit import Chem
    core=Chem.MolFromSmiles(core_smiles);group=Chem.MolFromSmiles(group_smiles)
    if core is None or group is None:return None
    combined=Chem.CombineMols(core,group);dummies=[a.GetIdx() for a in combined.GetAtoms() if a.GetAtomicNum()==0]
    if len(dummies)!=2 or any(combined.GetAtomWithIdx(i).GetDegree()!=1 for i in dummies):return None
    neighbors=[combined.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx() for i in dummies]
    try:
        rw=Chem.RWMol(combined);rw.AddBond(neighbors[0],neighbors[1],Chem.BondType.SINGLE)
        for i in sorted(dummies,reverse=True):rw.RemoveAtom(i)
        m=Chem.RemoveHs(rw.GetMol());Chem.SanitizeMol(m);Chem.RemoveStereochemistry(m)
        if m.GetNumAtoms()>80:return None
        return m
    except Exception:return None

class SmallGroupGenerator:
    def __init__(self,groups):
        from rdkit import Chem,RDLogger
        from rdkit.Chem import Descriptors,rdFingerprintGenerator
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog('rdApp.*');self.canon=rdMolStandardize.TautomerEnumerator()
        entries=[]
        for smi in sorted(set(groups)):
            m=Chem.MolFromSmiles(smi)
            if m is None:continue
            dummy=[a for a in m.GetAtoms() if a.GetAtomicNum()==0]
            ng=sum(a.GetAtomicNum()>1 for a in m.GetAtoms())
            if len(dummy)==1 and dummy[0].GetDegree()==1 and ng<=4:
                entries.append((Descriptors.ExactMolWt(m),smi,ng))
        self.entries=sorted(entries);self.masses=np.array([e[0] for e in self.entries])
        self.fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)

    @functools.lru_cache(maxsize=1024)
    def cores(self,smiles):
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        return [(core,Descriptors.ExactMolWt(Chem.MolFromSmiles(core)),nc) for core,nc in sorted({(r[0],r[2]) for r in decompose_groups(smiles)})]

    @functools.lru_cache(maxsize=4096)
    def fingerprint(self,smiles):
        from rdkit import Chem
        m=Chem.MolFromSmiles(smiles)
        return self.fpgen.GetFingerprint(m) if m is not None else None

    @functools.lru_cache(maxsize=16384)
    def identity(self,smiles):
        from rdkit import Chem
        m=Chem.MolFromSmiles(smiles)
        if m is None:return None,None
        Chem.RemoveStereochemistry(m);m=self.canon.Canonicalize(m)
        return Chem.MolToInchiKey(m).split('-')[0],Chem.MolToSmiles(m)

    def generate(self,reference_smiles,target_mass,ppm=10):
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        if not math.isfinite(target_mass) or target_mass<=0:return []
        tolerance=target_mass*ppm*1e-6;products={}
        for core,mass,nc in self.cores(reference_smiles):
            needed=target_mass-mass
            lo=np.searchsorted(self.masses,needed-tolerance);hi=np.searchsorted(self.masses,needed+tolerance,side='right')
            for gm,group,ng in self.entries[lo:hi]:
                if nc/(nc+ng)<.7:continue
                m=join_group(core,group)
                if m is None:continue
                error=abs(Descriptors.ExactMolWt(m)-target_mass)
                if error>tolerance:continue
                smi=Chem.MolToSmiles(m);products[smi]=error
        return [s for s,e in sorted(products.items(),key=lambda kv:(kv[1],kv[0]))[:128]]

    def augment(self,target_mass,baseline,analogs,pool,best_direct):
        from rdkit import DataStructs
        if best_direct>=.6:return list(baseline),dict(generated=0,inserted=0,skip_direct=True)
        candidates={}
        for key,sim in analogs[:25]:
            idx=pool['index'].get(key)
            if idx is None or sim<=0:continue
            ref=str(pool['smiles'][idx]);fp=self.fingerprint(ref)
            if fp is None:continue
            for smi in self.generate(ref,target_mass):
                product_fp=self.fingerprint(smi)
                score=sim**3*DataStructs.TanimotoSimilarity(fp,product_fp)
                candidates[smi]=max(score,candidates.get(smi,0.))
            if len(candidates)>=2000:
                candidates=dict(sorted(candidates.items(),key=lambda kv:(-kv[1],kv[0]))[:2000])
                break
        seen={self.identity(s)[0] for s in baseline};chosen=[]
        for smi,score in sorted(candidates.items(),key=lambda kv:(-kv[1],kv[0]))[:100]:
            key,canonical=self.identity(smi)
            if key and key not in seen:
                chosen.append(canonical);seen.add(key)
            if len(chosen)==5:break
        output=(list(baseline[:5])+chosen+list(baseline[5:]))[:25]
        assert output[:min(5,len(baseline))]==list(baseline[:5])
        return output,dict(generated=len(candidates),inserted=len(chosen),skip_direct=False)

SMALL_GROUP_CATALOG = ['*B(F)F', '*Br', '*C', '*C#C', '*C#CC', '*C#CCC', '*C#N', '*C(=C)C', '*C(=C)CO', '*C(=N)N', '*C(=O)C=C', '*C(=O)CC', '*C(=O)CCl', '*C(=O)CN', '*C(=O)CO', '*C(=O)NC', '*C(=O)NN', '*C(=O)O', '*C(=O)OC', '*C(=O)SC', '*C(=S)SC', '*C(C)(C)C', '*C(C)(C)F', '*C(C)(C)N', '*C(C)(C)O', '*C(C)(F)F', '*C(C)=CC', '*C(C)=O', '*C(C)C', '*C(C)C#C', '*C(C)C#N', '*C(C)CC', '*C(C)CO', '*C(C)CS', '*C(C)Cl', '*C(C)N', '*C(C)NC', '*C(C)O', '*C(C)OC', '*C(C)SC', '*C(Cl)(Cl)Cl', '*C(Cl)CCl', '*C(Cl)Cl', '*C(F)(F)Cl', '*C(F)(F)F', '*C(F)Cl', '*C(F)F', '*C(N)=O', '*C(N)CC', '*C(N)CO', '*C(O)(F)F', '*C(O)=NO', '*C(O)C=C', '*C(O)CC', '*C(O)CCl', '*C(O)CN', '*C(O)CO', '*C(O)O', '*C1(C)CC1', '*C1(C)CO1', '*C1(O)CC1', '*C1CC1', '*C1CC1C', '*C1CCC1', '*C1CO1', '*C1COC1', '*C1CSC1', '*C=C', '*C=C(C)C', '*C=C(Cl)Cl', '*C=CC', '*C=CCC', '*C=CCO', '*C=CCl', '*C=O', '*CC', '*CC#C', '*CC#CC', '*CC#N', '*CC(=C)C', '*CC(=O)O', '*CC(C)=O', '*CC(C)C', '*CC(C)O', '*CC(F)F', '*CC(N)=O', '*CC1CC1', '*CC1CO1', '*CC=C', '*CC=CC', '*CC=CCl', '*CC=O', '*CCC', '*CCC#C', '*CCC#N', '*CCC=C', '*CCCC', '*CCCF', '*CCCN', '*CCCO', '*CCCl', '*CCF', '*CCN', '*CCNC', '*CCO', '*CCOC', '*CCS', '*CCSC', '*CCl', '*CF', '*CI', '*CN', '*CN(C)C', '*CNC', '*CNCC', '*CNNC', '*CO', '*COC', '*COCC', '*CS', '*CSC', '*Cl', '*F', '*I', '*N', '*N(C)C', '*N(C)C=O', '*N(C)CC', '*N(C)N=O', '*N(C)OC', '*N=C(N)N', '*N=C=S', '*N=O', '*NC', '*NC(=N)N', '*NC(C)=O', '*NC(C)C', '*NC(N)=O', '*NC1CC1', '*NC=O', '*NCC', '*NCC#C', '*NCC#N', '*NCC=C', '*NCC=O', '*NCCC', '*NCCF', '*NCCN', '*NCCO', '*NCCS', '*NN', '*NNC', '*NO', '*NOC', '*NOCC', '*O', '*OB(F)F', '*OC', '*OC(C)=O', '*OC(C)C', '*OC(F)F', '*OC(N)=O', '*OC1CC1', '*OCC', '*OCC#C', '*OCC=C', '*OCCC', '*OCCF', '*OCCN', '*OCCO', '*OCCl', '*OO', '*P(=O)(O)O', '*S', '*S(=O)(=O)O', '*S(C)(=O)=O', '*S(N)(=O)=O', '*SC', '*SC(C)C', '*SCC', '*SCC=C', '*SCF', '*SSCC', '*[As](=O)(O)O', '*[H]']

def validate_submission(sub,sample):
    from rdkit import Chem
    if list(sub.columns)!=['molecule_id','smiles']:raise ValueError('Unexpected submission columns')
    if sub.molecule_id.duplicated().any() or sub.isna().any().any():raise ValueError('Missing or duplicate rows')
    if sub.molecule_id.tolist()!=sample.molecule_id.tolist():raise ValueError('Submission IDs/order mismatch')
    for smiles in sub.smiles:
        candidates=smiles.split(';')
        if not 1<=len(candidates)<=25:raise ValueError('Invalid candidate count')
        if any(not s or Chem.MolFromSmiles(s) is None for s in candidates):raise ValueError('Invalid candidate SMILES')

if __name__ == "__main__":
    main()
