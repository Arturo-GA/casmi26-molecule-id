"""A2(a) gate replicas of the public 0.509 pipeline (constants quoted from the decoded third-party code; see PROTOCOL.txt,
Anexo A). Each function works on one molecule's spectra (DataFrame rows with prec, adduct, ionization_mode, pos) and the
true neutral mass M; no third-party code is executed and no model weights are loaded."""
import numpy as np

# --- proton-convention neutral-mass table shared by casmi26-v3/v4b chem.ADDUCTS, Engine 2 pv.ADDUCTS (M = mz - D) ---
H, E, C, N, O = 1.00782503207, 0.00054857990, 12.0, 14.0030740048, 15.9949146196
NA, K, CL = 22.9897692809, 38.96370668, 34.96885268
PROTON, H2O = H - E, 2 * H + O
D_CHEM = {'[M+H]+': PROTON, '[M+NH4]+': N + 4 * H - E, '[M+Na]+': NA - E, '[M+K]+': K - E,
          '[M-H2O+H]+': PROTON - H2O, '[M-2H2O+H]+': PROTON - 2 * H2O, '[M-H]-': -PROTON,
          '[M-H2O-H]-': -PROTON - H2O, '[M+CH2O2-H]-': C + 2 * H + 2 * O - PROTON, '[M+Cl]-': CL + E}

# --- cell 23 mass prior table (7 adducts; water losses absent) and cell 09 constants ---
D_CELL23 = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
            '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
MASS_CENTER, MASS_FREE, MASS_FULL, MASS_W, MASS_LEAD_OFF = -1.5, 3.0, 8.0, 0.15, 5.0

# --- adduct vocabularies of model inputs ---
KIT_VOCAB = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+K]+', '[M+NH4]+', '[M+Cl]-', '[M+FA-H]-', '[M+H-H2O]+', '[M+2H]2+',
             '[M-2H]2-']                       # neural scorers (Saner v1 / v80 / VT kit): unknown -> index 0
N1C_ADDUCTS = ('[M+H]+', '[M-H]-')             # N-1c neighbour network nodes
GLACIER_ADDUCTS = ('[M+H]+',)                  # GLACIER input (N1 proxies handled separately)

# --- PubChem base tier (v13) lowest stored mass: data-level floor found by the S3 verifier (conf low) ---
PC_TIER_MIN = 150.0000173

# --- Engine 1 frag2 diagnostic losses that coincide with the loss of the adduct partner (fe_v4/fragcaps.py) ---
LOSS_TOL_DA, LOSS_TOL_PPM = 0.005, 10.0        # frag2.py L96, L589
ARTIFACT_LOSSES = {'[M+NH4]+': ('NH3', 17.026549, 'nh2', '[#7;H2,H3;!$([#7]-[#7,#8]);!$([#7]=*)]'),
                   '[M+CH2O2-H]-': ('CH2O2', 46.005479, 'cooh', '[CX3](=O)[OX2H1,OX1-]')}

# --- ExtLib (cell_29): window and veto ---
EXT_PPM, EXT_DA = 10e-6, 0.002                 # tol = q_prec*10e-6 + 0.002, m/z vs m/z, same mode
MB_PROTON = 1.007276                           # Source B synthetic precursor = exact_mass + 1.007276*mode
D_VETO = {a: -v for a, v in {'[M+H]+': -1.007276, '[M+NH4]+': -18.033823, '[M-H2O+H]+': -1.007276 + 18.010565,
                             '[M-2H2O+H]+': -1.007276 + 36.02113, '[M+Na]+': -22.989218, '[M+K]+': -38.963158,
                             '[M-H]-': 1.007276, '[M-H2O-H]-': 1.007276 + 18.010565, '[M+CH2O2-H]-': -44.998201,
                             '[M+Cl]-': -34.969402}.items()}   # neutral = prec + offset in the code; stored as M = prec - D


def veto_mass(g):
    """cell_29 'ours' veto: median over all spectra of prec + offset (proton convention, all ten)."""
    t, _ = median_target(g, D_VETO)
    return t


def veto_rejects(mass, M_veto):
    return np.isfinite(M_veto) and abs(mass - M_veto) > max(0.003, 1e-5 * M_veto)


def nm_spectra(g, table):
    """Per-spectrum neutral mass with a given table; NaN when the adduct is not in it."""
    off = g.adduct.map(table).astype(float).to_numpy()
    return g.prec.to_numpy(float) - off


def median_target(g, table, min_mass=None):
    nm = nm_spectra(g, table)
    ok = np.isfinite(nm)
    if min_mass is not None:
        ok &= nm > min_mass
    if not ok.any():
        return np.nan, nm
    return float(np.median(nm[ok])), nm


def ppm_target_minus_true(target, M):
    return (target - M) / M * 1e6


def window_symmetric(target, M, ppm):
    """Engine 2 / PubChem / DreaMS: target*(1-ppm*1e-6) <= M <= target*(1+ppm*1e-6) (DreaMS upper bound exclusive;
    irrelevant at float precision)."""
    if not np.isfinite(target):
        return False
    return target * (1 - ppm * 1e-6) <= M <= target * (1 + ppm * 1e-6)


def window_vt(target, M, lo=-3.0, hi=4.6):
    """VT tier: keep row iff lo <= (target - m)/m*1e6 <= hi."""
    if not np.isfinite(target):
        return False
    e = (target - M) / M * 1e6
    return lo <= e <= hi


def mass_prior(g, M):
    """Cell 23/24/26: molecule nm = median over spectra with a cell-23 adduct (nm > 50); truth ppm = (M - nm)/nm*1e6;
    penalty -0.15*min(1,(d-3)/5) beyond d = |ppm - (-1.5)| > 3; rank-1 rule fires on a leader with d > 5."""
    nm, _ = median_target(g, D_CELL23, min_mass=50.0)
    if not np.isfinite(nm):
        return dict(has_prior=False, ppm=np.nan, penalty=0.0, rank1_vulnerable=False)
    ppm = (M - nm) / nm * 1e6
    d = abs(ppm - MASS_CENTER)
    pen = 0.0 if d <= MASS_FREE else -MASS_W * min(1.0, (d - MASS_FREE) / (MASS_FULL - MASS_FREE))
    return dict(has_prior=True, ppm=ppm, penalty=pen, rank1_vulnerable=d > MASS_LEAD_OFF)


def merged_item_consistency(g, table=D_CHEM, tol_da=0.01):
    """FPNet merged per-polarity item (VT, PubChem, Engine 1): prec = median raw precursor of the polarity group, adduct =
    most frequent label (first occurrence wins ties). Inconsistent when that (prec, adduct) pair implies a neutral mass
    more than tol_da away from the truth's neutral mass."""
    out = []
    for pol, gg in g.groupby('ionization_mode', sort=False):
        ads = list(gg.adduct)
        lab = max(ads, key=ads.count)
        prec = float(np.median(gg.prec.to_numpy(float)))
        off = table.get(lab, np.nan)
        out.append(dict(pol=pol, n=len(ads), n_types=len(set(ads)), label=lab, prec=prec,
                        inconsistent=bool(np.isfinite(off)) and len(set(ads)) > 1 and abs(prec - off - g.M.iloc[0]) > tol_da))
    return out


def merged_item_engine2(g, table=D_CHEM, tol_da=0.01):
    """Engine 2 merged model (pv_fp.molecule_logits): one pseudo-spectrum per molecule, median raw precursor over ALL
    spectra, FIRST row's adduct, mean polarity."""
    lab = g.adduct.iloc[0]
    prec = float(np.median(g.prec.to_numpy(float)))
    off = table.get(lab, np.nan)
    return dict(label=lab, prec=prec, mixed=g.adduct.nunique() > 1,
                inconsistent=bool(np.isfinite(off)) and abs(prec - off - g.M.iloc[0]) > tol_da)
