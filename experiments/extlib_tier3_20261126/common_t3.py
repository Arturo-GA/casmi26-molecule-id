"""E2 / EXTLIB-T3: shared functions (see PROTOCOL.txt).

Copied, not imported, so that this folder is self-contained and no bytecode is written into other experiments:
  - cosine(): ishan/cell_29.py calc_cosine (decoded public 0.509 notebook, scratchpad w1/public_base/ishan), unchanged;
  - ADD (veto offsets), PROTON, window, veto: cell_29 lines 173-203 (also experiments/a2_diez_aductos_20261124/gates.py);
  - with_convention(), E_MASS: experiments/a2_diez_aductos_20261124/common.py;
  - plain_key(), metric_key(): tools/metric_key.py (the metric's identity);
  - e180x_sets(): ishan/cell_47.py ex_sets (E180X tiers A/B).
check_contracts.py verifies every copy against its source. No third-party code is executed here and no weights are loaded.
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')

# ---- constants of the ExtLib cell (cell_29) with the FIX3 massbank fix ----
TAU, TIER2_TAU, K_PEAKS, LIB_TAU = 0.80, 0.72, 4, 0.90
PROTON = 1.007276
EXT_PPM, EXT_DA = 10e-6, 0.002            # window: q_prec * 10e-6 + 0.002 (m/z against m/z, same mode)
COS_TOL = 0.015
VETO_DA, VETO_PPM = 0.003, 10e-6          # |exact mass - molecule mass| <= max(0.003, 10e-6 * M)
ADD = {'[M+H]+': -1.007276, '[M+NH4]+': -18.033823, '[M-H2O+H]+': -1.007276 + 18.010565, '[M-2H2O+H]+': -1.007276 + 36.02113,
       '[M+Na]+': -22.989218, '[M+K]+': -38.963158, '[M-H]-': 1.007276, '[M-H2O-H]-': 1.007276 + 18.010565,
       '[M+CH2O2-H]-': -44.998201, '[M+Cl]-': -34.969402}   # neutral = prec + ADD[adduct]
E_MASS = 0.00054858                       # hidden test: positive precursors lower by one electron mass
GRID = (0.60, 0.62, 0.64, 0.66, 0.68, 0.70)


def cosine(qm, qi, rm, ri, tol=COS_TOL):
    """cell_29 calc_cosine: sqrt intensities, L2, greedy one-to-one matching within tol. -> (score, n_matched)."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, 'left')
    j1 = np.searchsorted(rm, qm + tol, 'right')
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j)
        s += p; n += 1
    return float(s), n


def prep_peaks(mz, it, prec):
    """cell_29 query peaks: mz > 0, it > 0, mz <= prec + 0.5, sorted by m/z."""
    m = np.asarray(mz, dtype=np.float64)
    i = np.asarray(it, dtype=np.float64)
    ok = (m > 0) & (i > 0) & (m <= prec + 0.5)
    m, i = m[ok], i[ok]
    o = np.argsort(m)
    return m[o], i[o]


def mode_of(ion):
    return 1 if 'pos' in str(ion).lower() else -1


def veto_mass(adducts, precs):
    """cell_29 _mol_mass: median over spectra of prec + ADD[adduct] (adduct in the table, prec > 0); NaN if none."""
    v = [float(p) + ADD[a] for a, p in zip(adducts, precs) if a in ADD and float(p) > 0]
    return float(np.median(v)) if v else float('nan')


def veto_ok(mass, M):
    """cell_29 _ext_mass_ok: no usable adduct or no mass -> True; else |mass - M| <= max(0.003, 10e-6 * M)."""
    if not np.isfinite(M) or mass is None or not np.isfinite(mass):
        return True
    return abs(mass - M) <= max(VETO_DA, VETO_PPM * M)


def with_convention(df, conv):
    """'train': precursors as given; 'hidden': positive precursors minus one electron mass (negative unchanged)."""
    d = df.copy()
    pos = d.ionization_mode.astype(str).eq('positive')
    if conv == 'train':
        d['prec'] = d.precursor_mz.astype(float)
    elif conv == 'hidden':
        d['prec'] = d.precursor_mz.astype(float) - np.where(pos, E_MASS, 0.0)
    else:
        raise ValueError(conv)
    return d


_TAUT = None
_KEYS = {}


def plain_key(smiles):
    """tools/metric_key.py plain_key (stereo removed, no tautomer canonicalisation)."""
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    try:
        return Chem.MolToInchiKey(m)[:14] or None
    except Exception:
        return None


def metric_key(smiles):
    """tools/metric_key.py metric_key: stereo removed -> canonical tautomer (RDKit) -> InChIKey14 (cached)."""
    global _TAUT
    if smiles in _KEYS:
        return _KEYS[smiles]
    m = Chem.MolFromSmiles(smiles) if smiles else None
    k = None
    if m is not None:
        Chem.RemoveStereochemistry(m)
        try:
            if _TAUT is None:
                _TAUT = rdMolStandardize.TautomerEnumerator()
            k = Chem.MolToInchiKey(_TAUT.Canonicalize(m))[:14] or None
        except Exception:
            k = None
    _KEYS[smiles] = k
    return k


def ext_key(smiles):
    """E180X / ExtLib identity: RDKit MolToInchiKey(MolFromSmiles(s))[:14] (no stereo removal; first block is stereo-free)."""
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        return Chem.MolToInchiKey(m)[:14] or None
    except Exception:
        return None


def load_massbank_b1(path):
    """Source B as the FIX3 cell builds it: is_casmi_subset False, SMILES present, >= 3 positive peaks; neutral mass =
    ExactMolWt(SMILES) (rows whose SMILES does not parse are skipped); synthetic precursor = mass + 1.007276 * mode.
    -> {mode: dict(P, mz, it, smi, mass, ik)} sorted by precursor (stable, file order within ties), info."""
    mb = pd.read_parquet(path, columns=['smiles', 'inchikey', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])
    n_all = len(mb)
    mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()].reset_index(drop=True)
    w = {}
    rows = []
    for r in mb.itertuples(index=False):
        mode = mode_of(r.ion_mode)
        s = str(r.smiles)
        if s not in w:
            m = Chem.MolFromSmiles(s)
            w[s] = float(Descriptors.ExactMolWt(m)) if m is not None else None
        nm = w[s]
        if nm is None:
            continue
        a = np.asarray(r.mzs, dtype=np.float64)
        b = np.asarray(r.intensities, dtype=np.float64)
        ok = (a > 0) & (b > 0)
        a, b = a[ok], b[ok]
        if len(a) < 3:
            continue
        o = np.argsort(a)
        rows.append((mode, nm + PROTON * mode, a[o], b[o], s, nm, str(r.inchikey)[:14] if isinstance(r.inchikey, str) else None))
    out = {}
    for mode in (1, -1):
        rr = [x for x in rows if x[0] == mode]
        order = np.argsort([x[1] for x in rr], kind='stable')
        rr = [rr[i] for i in order]
        out[mode] = dict(P=np.array([x[1] for x in rr], dtype=np.float64), mz=[x[2] for x in rr], it=[x[3] for x in rr],
                         smi=np.array([x[4] for x in rr], dtype=object), mass=np.array([x[5] for x in rr], dtype=np.float64),
                         ik=np.array([x[6] for x in rr], dtype=object))
    info = dict(rows_file=int(n_all), rows_after_filter=int(len(mb)), refs=int(len(rows)), refs_pos=int(len(out[1]['P'])),
                refs_neg=int(len(out[-1]['P'])), smiles_unparsed=int(sum(v is None for v in w.values())),
                smiles_unique=int(len(w)))
    return out, info


def best_match(queries, refs, truth_plain=None):
    """Best (cosine, n_matched, mode, ref index) over every spectrum of a molecule and every reference of the same mode in
    the window; n_matched >= K_PEAKS; strict '>' keeps the first one in (spectrum, precursor) order, as cell_29.
    queries: list of dict(mode, prec, mz, it). Also: whether a reference of the truth (plain key) is in some window."""
    best = (0.0, 0, None, None)
    reach = False
    n_cmp = 0
    for q in queries:
        R = refs[q['mode']]
        tol = q['prec'] * EXT_PPM + EXT_DA
        lo = int(np.searchsorted(R['P'], q['prec'] - tol, 'left'))
        hi = int(np.searchsorted(R['P'], q['prec'] + tol, 'right'))
        for j in range(lo, hi):
            if truth_plain is not None and R['ik'][j] == truth_plain:
                reach = True
            c, n = cosine(q['mz'], q['it'], R['mz'][j], R['it'][j])
            n_cmp += 1
            if n >= K_PEAKS and c > best[0]:
                best = (c, n, q['mode'], j)
    return best, reach, n_cmp


def e180x_sets(train_path, pool_meta_path, natural_products_path):
    """cell_47 ex_sets: tier A = enveda-180 keys minus natural-product keys; tier B = keys of the other train libraries
    (not enveda-180, not enveda-np-examples) minus enveda-180 minus natural-product keys."""
    tbl = pq.read_table(train_path, columns=['ingest_lib', 'inchikey14']).to_pandas().drop_duplicates()
    e180 = set(tbl.loc[tbl['ingest_lib'] == 'enveda-180', 'inchikey14'].dropna())
    other = set(tbl.loc[~tbl['ingest_lib'].isin(['enveda-180', 'enveda-np-examples']), 'inchikey14'].dropna())
    pm = pq.read_table(pool_meta_path, columns=['key', 'src']).to_pandas()
    nat = set(pm.loc[pm['src'] >= 2, 'key'])
    cols = pq.read_schema(natural_products_path).names
    df = pq.read_table(natural_products_path, columns=[c for c in ('ik14', 'scorer_key') if c in cols]).to_pandas()
    for c in df.columns:
        nat |= set(df[c].dropna())
    tier_a = e180 - nat
    tier_b = (other - e180) - nat
    info = dict(e180=len(e180), other=len(other), natural=len(nat), tier_a=len(tier_a), tier_b=len(tier_b))
    return tier_a, tier_b, info


def apply_t3(keys, ins_key):
    """Insert the structure with metric key ins_key at rank 3 of a list given by its metric keys.
    -> (new keys, action) with action 'null' (already in ranks 1-3), 'move' (from rank >= 4 to 3) or 'insert' (new, the
    last entry drops out at 25). Ranks 1-2 never change."""
    if len(keys) < 2:
        return list(keys), 'null'
    if ins_key in keys[:3]:
        return list(keys), 'null'
    if ins_key in keys[3:]:
        s = keys.index(ins_key, 3)
        return keys[:2] + [ins_key] + keys[2:s] + keys[s + 1:], 'move'
    return (keys[:2] + [ins_key] + keys[2:])[:25], 'insert'


def rr(keys, truth, k=25):
    """Reciprocal rank of the first hit among the first k entries (tools/metric_key.reciprocal_rank)."""
    for i, x in enumerate(keys[:k], 1):
        if x is not None and x == truth:
            return 1.0 / i
    return 0.0


def truth_rank(keys, truth, k=25):
    for i, x in enumerate(keys[:k], 1):
        if x is not None and x == truth:
            return i
    return None


def equilibrium(ranks):
    """Rank-3 break-even precision from the base lists. ranks: truth rank per list (1..25 or None).
    C = mean over all lists of the loss of a wrong insertion at rank 3; G = mean over lists with the truth outside 1-3 of the
    gain of a right one; p* = C / (C + G)."""
    cost, gain = [], []
    for r in ranks:
        if r is not None and 3 <= r <= 24:
            cost.append(1.0 / r - 1.0 / (r + 1))
        elif r == 25:
            cost.append(1.0 / 25)
        else:
            cost.append(0.0)
        if r is None:
            gain.append(1.0 / 3)
        elif r >= 4:
            gain.append(1.0 / 3 - 1.0 / r)
    C = float(np.mean(cost)) if cost else float('nan')
    G = float(np.mean(gain)) if gain else float('nan')
    return dict(C=C, G=G, p_star=C / (C + G) if (C + G) > 0 else float('nan'), lists=len(ranks), lists_gain=len(gain))
