"""A2(a): auditoria de los diez aductos en la tuberia publica de 0,509 (ver PROTOCOL.txt y su Anexo A).

Reimplementa, sin ejecutar codigo de terceros ni cargar pesos, cada compuerta que convierte precursor + aducto en masa
neutra, ventana, tolerancia o entrada de modelo, y mide en los 250 ejemplos NP (y en un contraste de enveda-180) si la
verdad queda dentro, con la convencion de train y con la correccion del electron del test oculto."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import gates as G  # noqa: E402

T0 = time.time()
RUN_DIR = Path(os.environ.get('CASMI_RUN_DIR', Path(__file__).parent / 'results'))
RUN_DIR.mkdir(parents=True, exist_ok=True)
SEED = int(os.environ.get('CASMI_SEED', '0'))
CONVS = ('train', 'hidden')
EXT_META = C.ROOT / 'research/external/extlib_gnps_full/ext_meta.parquet'
ICE_ADDUCTS = ('[M+H]+', '[M+Na]+')
N1_PROXY = ('[M+NH4]+', '[M-H2O+H]+')
APRIOR_TA = {'[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+Cl]-'}
APRIOR_OBS = ('[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+')
WATER = ('[M-H2O+H]+', '[M-2H2O+H]+', '[M-H2O-H]-')


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


# ------------------------------------------------------------------------------------------------ per molecule
def molecule_record(g, ctx=None):
    """All gate outcomes for one molecule (g already carries 'prec' for one convention)."""
    M = float(g.M.iloc[0])
    ads = list(g.adduct)
    sads = set(ads)
    r = dict(n_spectra=len(g), n_adducts=len(sads), polarity=('pos' if g.pos.all() else 'neg' if (~g.pos).all() else 'mixed'),
             adducts='+'.join(sorted(sads)), M=M)
    # hard windows (Engine 1 pool, Engine 2 pool, PubChem, DreaMS tail: same table, same median, +-10 ppm)
    t, nm = G.median_target(g, G.D_CHEM)
    r['target_ppm'] = G.ppm_target_minus_true(t, M) if np.isfinite(t) else np.nan
    r['W10_keep'] = G.window_symmetric(t, M, 10.0)
    r['W30_keep'] = G.window_symmetric(t, M, 30.0)
    r['GEN_keep'] = bool(np.isfinite(t) and abs(M - t) <= max(0.004, t * 1e-5))
    r['VT_keep'] = G.window_vt(t, M)
    nm0 = nm[0]                                   # LOTUS backfill: first spectrum's nm, +-15 ppm
    r['LOTUS_keep'] = bool(np.isfinite(nm0) and abs(M - nm0) <= nm0 * 15e-6)
    fin = nm[np.isfinite(nm)]
    r['max_dev_from_median_da'] = float(np.max(np.abs(fin - t))) if len(fin) else np.nan
    # soft: cell 23 mass prior, rank-1 rule
    mp = G.mass_prior(g, M)
    r.update({f'MP_{k}': v for k, v in mp.items()})
    r['MP_water_only'] = all(a in WATER for a in ads)
    r['MP_dropped_spectra'] = int(sum(a in WATER for a in ads))
    # Engine 2 ranker mass block: |ppm + 1.5| with ppm = (M - target)/target
    r['E2_mass_feature_abs'] = abs((M - t) / t * 1e6 + 1.5) if np.isfinite(t) else np.nan
    # model-input support
    kit0 = [a not in G.KIT_VOCAB for a in ads]
    r['KIT_idx0_spectra'] = int(sum(kit0))
    r['KIT_all_idx0'] = all(kit0)
    r['N1C_node'] = any(a in G.N1C_ADDUCTS for a in ads)
    r['ICE_covered'] = bool(((g.adduct.isin(ICE_ADDUCTS)) & g.pos).any())
    r['GL_H1'] = '[M+H]+' in sads
    r['GL_N1_proxy'] = (not r['GL_H1']) and bool(((g.adduct.isin(N1_PROXY)) & g.pos).any())
    r['FRAG_GAP_only'] = not (r['ICE_covered'] or r['GL_H1'] or r['GL_N1_proxy'])
    r['APRIOR_qualifies'] = bool(sads & APRIOR_TA)
    r['APRIOR_y_all_zero'] = r['APRIOR_qualifies'] and not (sads & set(APRIOR_OBS))
    merged = G.merged_item_consistency(g)
    r['MERGED_inconsistent'] = any(x['inconsistent'] for x in merged)
    r['MERGED_mixed_polarity_group'] = any(x['n_types'] > 1 for x in merged)
    e2m = G.merged_item_engine2(g)
    r['E2_MERGED_inconsistent'] = e2m['inconsistent']
    # PubChem base tier floor (data-level) and Engine 1 first-16 truncation
    r['PC_tier_ok'] = M >= G.PC_TIER_MIN
    r['E1_over16'] = len(g) > 16
    r['E1_lost_adduct_after16'] = bool(set(g.adduct.iloc[16:]) - set(g.adduct.iloc[:16])) if len(g) > 16 else False
    if ctx is None:
        return r
    # Engine 1 frag2 artifact: adduct-partner loss read as a structural diagnostic loss
    for a, (lname, lmass, cap, _) in G.ARTIFACT_LOSSES.items():
        tag = 'NH4' if a == '[M+NH4]+' else 'FA'
        peak = False
        for _, s in g[g.adduct == a].iterrows():
            mz, it = ctx['peaks'][s.row]
            if len(mz):
                loss = s.prec - mz
                tol = max(G.LOSS_TOL_DA, s.prec * G.LOSS_TOL_PPM * 1e-6)
                peak |= bool(((np.abs(loss - lmass) <= tol) & (it > 0)).any())
        r[f'ART_{tag}_spectra'] = int((g.adduct == a).sum())
        r[f'ART_{tag}_partner_peak'] = peak
        r[f'ART_{tag}_truth_has_{cap}'] = ctx['caps'][g.inchikey14.iloc[0]][cap]
    # ExtLib: source A / B reachability of the truth, and wrong-mass decoys in the windows (upper bound of blocking)
    key = g.inchikey14.iloc[0]
    Mv = G.veto_mass(g)
    reachA = reachB = anyA = False
    decA = decB = decA_nonH = decB_nonH = False
    for _, s in g.iterrows():
        mode = 1 if s.pos else -1
        tol = s.prec * G.EXT_PPM + G.EXT_DA
        nonH = s.adduct not in ('[M+H]+', '[M-H]-')
        for src in ('A', 'B'):
            P, K, Ms = ctx[f'ext{src}'][mode]
            lo, hi = np.searchsorted(P, s.prec - tol, 'left'), np.searchsorted(P, s.prec + tol, 'right')
            if hi <= lo:
                continue
            ks, ms = K[lo:hi], Ms[lo:hi]
            hit = bool((ks == key).any())
            dec = bool(any(G.veto_rejects(m, Mv) for m in ms if np.isfinite(m)))
            if src == 'A':
                reachA |= hit
                decA |= dec
                decA_nonH |= dec and nonH
            else:
                reachB |= hit
                decB |= dec
                decB_nonH |= dec and nonH
        anyA |= mode in ctx['extA_keys_by_mode'].get(key, set())
    r['EXT_struct_in_A'] = key in ctx['extA_keys_by_mode']
    r['EXT_struct_in_A_same_mode'] = anyA
    r['EXT_reachable'] = reachA
    r['EXTB_struct_in_B'] = key in ctx['extB_keys']
    r['EXTB_reachable'] = reachB
    r['EXT_reachable_AB'] = reachA or reachB
    r['EXT_decoyA_window'] = decA
    r['EXT_decoyB_window'] = decB
    r['EXT_decoy_nonH_window'] = decA_nonH or decB_nonH
    return r


def spectrum_records(d):
    """Per-spectrum readout of the hard windows and tables (isolates adduct-specific breaks)."""
    off = d.adduct.map(G.D_CHEM).astype(float)
    nm = d.prec - off
    e_ppm = (nm - d.M) / d.M * 1e6
    out = pd.DataFrame({'adduct': d.adduct, 'pos': d.pos, 'nm_ppm': e_ppm,
                        'W10_keep': (d.M >= nm * (1 - 1e-5)) & (d.M <= nm * (1 + 1e-5)),
                        'VT_keep': (e_ppm >= -3.0) & (e_ppm <= 4.6),
                        'in_cell23_table': d.adduct.isin(list(G.D_CELL23)),
                        'kit_idx0': ~d.adduct.isin(G.KIT_VOCAB)})
    return out


def run_panel(df, name, ctx=None):
    rows_m, rows_s = [], []
    for conv in CONVS:
        d = C.with_convention(df, conv)
        s = spectrum_records(d)
        s['conv'] = conv
        rows_s.append(s)
        for key, g in d.groupby('inchikey14', sort=False):
            r = molecule_record(g, ctx)
            r.update(inchikey14=key, conv=conv)
            rows_m.append(r)
    log(f'{name}: {df.inchikey14.nunique()} moleculas, {len(df)} espectros')
    return pd.DataFrame(rows_m), pd.concat(rows_s, ignore_index=True)


def subsample(df, sizes, reps=200, seed=0):
    """Share of molecules excluded or affected when each molecule keeps k spectra (k from the visible test)."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in C.with_convention(df, 'hidden').groupby('inchikey14', sort=False)]
    acc = {k: [] for k in ('W10_excl', 'VT_excl', 'MP_pen', 'MP_r1', 'MP_noprior', 'MERGED_incons', 'KIT_all0')}
    for _ in range(reps):
        c = dict.fromkeys(acc, 0)
        for g in groups:
            k = int(rng.choice(sizes))
            sub = g.sample(min(k, len(g)), random_state=int(rng.integers(1 << 31)))
            M = float(sub.M.iloc[0])
            t, _ = G.median_target(sub, G.D_CHEM)
            c['W10_excl'] += not G.window_symmetric(t, M, 10.0)
            c['VT_excl'] += not G.window_vt(t, M)
            mp = G.mass_prior(sub, M)
            c['MP_pen'] += mp['penalty'] < 0
            c['MP_r1'] += mp['rank1_vulnerable']
            c['MP_noprior'] += not mp['has_prior']
            c['MERGED_incons'] += any(x['inconsistent'] for x in G.merged_item_consistency(sub))
            c['KIT_all0'] += all(a not in G.KIT_VOCAB for a in sub.adduct)
        for k in acc:
            acc[k].append(c[k] / len(groups))
    return {k: dict(mean=round(float(np.mean(v)), 4), p5=round(float(np.percentile(v, 5)), 4),
                    p95=round(float(np.percentile(v, 95)), 4)) for k, v in acc.items()}


def summarize(mol, spec, name):
    out = {}
    for conv in CONVS:
        m = mol[mol.conv == conv]
        s = spec[spec.conv == conv]
        n = len(m)
        o = dict(molecules=n)
        for gate in ('W10_keep', 'W30_keep', 'GEN_keep', 'VT_keep', 'LOTUS_keep'):
            o[gate.replace('_keep', '_excluded')] = int((~m[gate]).sum())
        o['target_ppm_quantiles'] = {q: round(float(m.target_ppm.quantile(q)), 2) for q in (0.01, 0.025, 0.05, 0.5, 0.95, 0.975, 0.99)}
        o['max_dev_from_median_gt_0.01Da'] = int((m.max_dev_from_median_da > 0.01).sum())
        o['MP'] = dict(no_prior=int((~m.MP_has_prior).sum()), water_only=int(m.MP_water_only.sum()),
                       molecules_with_dropped_spectra=int((m.MP_dropped_spectra > 0).sum()),
                       truth_penalised=int((m.MP_penalty < 0).sum()), truth_full_penalty=int((m.MP_penalty <= -G.MASS_W + 1e-12).sum()),
                       rank1_vulnerable=int(m.MP_rank1_vulnerable.sum()),
                       ppm_by_polarity={p: round(float(g.MP_ppm.median()), 2) for p, g in m.groupby('polarity')},
                       ppm_quantiles={q: round(float(m.MP_ppm.quantile(q)), 2) for q in (0.025, 0.5, 0.975)})
        o['E2_mass_feature_abs_median'] = round(float(m.E2_mass_feature_abs.median()), 2)
        o['KIT'] = dict(spectra_idx0=int(s.kit_idx0.sum()), spectra=len(s), molecules_any_idx0=int((m.KIT_idx0_spectra > 0).sum()),
                        molecules_all_idx0=int(m.KIT_all_idx0.sum()))
        o['N1C_no_node'] = int((~m.N1C_node).sum())
        o['ICE_not_covered'] = int((~m.ICE_covered).sum())
        o['GL'] = dict(h1=int(m.GL_H1.sum()), n1_proxy=int(m.GL_N1_proxy.sum()), frag_gap_only=int(m.FRAG_GAP_only.sum()))
        o['APRIOR'] = dict(not_qualifying=int((~m.APRIOR_qualifies).sum()), y_all_zero=int(m.APRIOR_y_all_zero.sum()))
        o['MERGED'] = dict(per_polarity_inconsistent=int(m.MERGED_inconsistent.sum()), engine2_inconsistent=int(m.E2_MERGED_inconsistent.sum()),
                           mixed_adduct_polarity_group=int(m.MERGED_mixed_polarity_group.sum()))
        o['PC_tier_below_floor'] = int((~m.PC_tier_ok).sum())
        o['E1_over16'] = dict(molecules=int(m.E1_over16.sum()), lost_adduct=int(m.E1_lost_adduct_after16.sum()))
        if 'EXT_reachable' in m:
            o['EXT'] = dict(struct_in_A=int(m.EXT_struct_in_A.sum()), struct_in_A_same_mode=int(m.EXT_struct_in_A_same_mode.sum()),
                            reachable_A=int(m.EXT_reachable.sum()), struct_in_B=int(m.EXTB_struct_in_B.sum()),
                            reachable_B=int(m.EXTB_reachable.sum()), reachable_A_or_B=int(m.EXT_reachable_AB.sum()),
                            in_lib_but_unreachable=int(((m.EXT_struct_in_A | m.EXTB_struct_in_B) & ~m.EXT_reachable_AB).sum()),
                            decoy_window_A=int(m.EXT_decoyA_window.sum()), decoy_window_B=int(m.EXT_decoyB_window.sum()),
                            decoy_window_nonH_spectrum=int(m.EXT_decoy_nonH_window.sum()))
            art = {}
            for tag, cap in (('NH4', 'nh2'), ('FA', 'cooh')):
                has = m[f'ART_{tag}_spectra'] > 0
                pk = has & m[f'ART_{tag}_partner_peak']
                art[tag] = dict(molecules=int(has.sum()), partner_peak=int(pk.sum()),
                                truth_has_cap=int((pk & m[f'ART_{tag}_truth_has_{cap}']).sum()),
                                truth_lacks_cap=int((pk & ~m[f'ART_{tag}_truth_has_{cap}']).sum()))
            o['ART'] = art
        # per-adduct spectrum readout
        pa = {}
        for a, ga in s.groupby('adduct'):
            pa[a] = dict(n=len(ga), W10_excl=round(float((~ga.W10_keep).mean()), 4), VT_excl=round(float((~ga.VT_keep).mean()), 4),
                         nm_ppm_median=round(float(ga.nm_ppm.median()), 2), nm_ppm_p2_5=round(float(ga.nm_ppm.quantile(0.025)), 2),
                         nm_ppm_p97_5=round(float(ga.nm_ppm.quantile(0.975)), 2), in_cell23=bool(ga.in_cell23_table.iloc[0]),
                         kit_idx0=bool(ga.kit_idx0.iloc[0]))
        o['per_adduct_spectra'] = pa
        out[conv] = o
    return out


def per_adduct_molecules(df, mol):
    """Molecules carrying each adduct, and how many of them each gate affects (hidden convention)."""
    m = mol[mol.conv == 'hidden'].set_index('inchikey14')
    carry = df.groupby('inchikey14').adduct.agg(set)
    res = {}
    for a in C.TEN:
        keys = carry[carry.map(lambda s: a in s)].index
        mm = m.loc[m.index.intersection(keys)]
        res[a] = dict(molecules=len(mm), W10_excluded=int((~mm.W10_keep).sum()), VT_excluded=int((~mm.VT_keep).sum()),
                      MP_no_prior=int((~mm.MP_has_prior).sum()), MP_penalised=int((mm.MP_penalty < 0).sum()),
                      MP_rank1_vulnerable=int(mm.MP_rank1_vulnerable.sum()), KIT_all_idx0=int(mm.KIT_all_idx0.sum()),
                      N1C_no_node=int((~mm.N1C_node).sum()), FRAG_GAP_only=int(mm.FRAG_GAP_only.sum()),
                      MERGED_inconsistent=int(mm.MERGED_inconsistent.sum()),
                      EXT_reachable=int(mm.EXT_reachable.sum()) if 'EXT_reachable' in mm else None)
    return res


def centre_scan(mol):
    """A2(c): truths penalised / rank-1-vulnerable under alternative mass-prior centres (hidden convention)."""
    m = mol[(mol.conv == 'hidden') & mol.MP_has_prior]
    out = {}
    for c in (-1.5, -1.0, -0.5, -0.25, 0.0, 0.5):
        d = (m.MP_ppm - c).abs()
        out[str(c)] = dict(penalised=int((d > G.MASS_FREE).sum()), rank1_vulnerable=int((d > G.MASS_LEAD_OFF).sum()), n=len(m))
    return out


def decide(np_sum, per_ad):
    """Pre-registered criterion (PROTOCOL.txt)."""
    h = np_sum['hidden']
    pa = h['per_adduct_spectra']
    mh_ok = pa['[M+H]+']['W10_excl'] <= 0.05
    broken_by_data = []
    for gate in ('W10_excl', 'VT_excl'):
        ok_mh = pa['[M+H]+'][gate] <= 0.05
        for a, v in pa.items():
            if v['n'] >= 5 and v[gate] >= 0.20 and ok_mh:
                broken_by_data.append(dict(gate=gate, adduct=a, n=v['n'], excluded_share=v[gate]))
    hard_excl = {g: h[g] for g in ('W10_excluded', 'GEN_excluded', 'VT_excluded', 'LOTUS_excluded')}
    soft = dict(MP_no_prior_water_only=h['MP']['water_only'], MP_truth_penalised=h['MP']['truth_penalised'],
                MP_rank1_vulnerable=h['MP']['rank1_vulnerable'], KIT_all_idx0=h['KIT']['molecules_all_idx0'],
                KIT_any_idx0=h['KIT']['molecules_any_idx0'], N1C_no_node=h['N1C_no_node'], FRAG_GAP_only=h['GL']['frag_gap_only'],
                APRIOR_y_all_zero=h['APRIOR']['y_all_zero'], MERGED_inconsistent=h['MERGED']['per_polarity_inconsistent'],
                E2_MERGED_inconsistent=h['MERGED']['engine2_inconsistent'])
    hard_excl['PC_tier_below_floor'] = h['PC_tier_below_floor']
    if 'ART' in h:
        soft['ART_NH4_truth_lacks_nh2'] = h['ART']['NH4']['truth_lacks_cap']
        soft['ART_FA_truth_lacks_cooh'] = h['ART']['FA']['truth_lacks_cap']
        soft['EXT_in_lib_but_unreachable'] = h['EXT']['in_lib_but_unreachable']
        soft['EXT_decoy_nonH_window'] = h['EXT']['decoy_window_nonH_spectrum']
    priority_hard = {k: v for k, v in hard_excl.items() if v >= 5}
    priority_soft = {k: v for k, v in soft.items() if v >= 13}
    return dict(MH_W10_ok=mh_ok, broken_by_data=broken_by_data, hard_exclusions_hidden=hard_excl, soft_affected_hidden=soft,
                priority_hard=priority_hard, priority_soft=priority_soft,
                fix_before_A2b=bool(priority_hard or priority_soft))


MASSBANK = C.ROOT / '.cache/r80_polarity/recovery_v1/mounts/casmi-2026-spectral-library-massbankharmonized/spectra.parquet'


def _exact_masses(smiles):
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    out = {}
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out[s] = Descriptors.ExactMolWt(m) if m is not None else np.nan
    return out


def _windows_needed(P, precs, pad=0.001):
    """Row indices of a precursor-sorted reference array that fall in any query window (10 ppm + 2 mDa, padded)."""
    idx = set()
    for p in precs:
        tol = p * G.EXT_PPM + G.EXT_DA + pad
        lo, hi = np.searchsorted(P, p - tol, 'left'), np.searchsorted(P, p + tol, 'right')
        idx.update(range(lo, hi))
    return sorted(idx)


def _ext_arrays(df, prec_col, key_col, smi_col, precs_by_mode):
    out = {}
    for mode in (1, -1):
        d = df[df['mode'] == mode].sort_values(prec_col, kind='stable')
        P = d[prec_col].to_numpy(float)
        K = d[key_col].astype(str).to_numpy()
        S = d[smi_col].to_numpy()
        need = _windows_needed(P, precs_by_mode[mode])
        Ms = np.full(len(P), np.nan)
        em = _exact_masses({S[i] for i in need})
        for i in need:
            Ms[i] = em[S[i]]
        out[mode] = (P, K, Ms)
    return out


def build_context(npx):
    from rdkit import Chem
    t0 = time.time()
    pk = pd.read_parquet(C.ROOT / 'data/train.parquet', columns=['ingest_lib', 'inchikey14', 'precursor_mz', 'ms2_mzs',
                                                                 'ms2_normalized_intensities'],
                         filters=[('ingest_lib', '=', 'enveda-np-examples')]).reset_index(drop=True)
    assert (pk.inchikey14.to_numpy() == npx.inchikey14.to_numpy()).all()
    assert np.allclose(pk.precursor_mz.to_numpy(float), npx.precursor_mz.to_numpy(float))
    peaks = {i: (np.asarray(a, float), np.asarray(b, float)) for i, (a, b) in enumerate(zip(pk.ms2_mzs, pk.ms2_normalized_intensities))}
    caps = {}
    pats = {cap: Chem.MolFromSmarts(sm) for _, (_, _, cap, sm) in G.ARTIFACT_LOSSES.items()}
    for key, smi in npx.groupby('inchikey14').normalized_smiles.first().items():
        m = Chem.MolFromSmiles(smi)
        caps[key] = {cap: bool(m is not None and m.HasSubstructMatch(p)) for cap, p in pats.items()}
    precs_by_mode = {1: [], -1: []}
    for conv in CONVS:
        d = C.with_convention(npx, conv)
        for p, pos in zip(d.prec, d.pos):
            precs_by_mode[1 if pos else -1].append(float(p))
    ext = pd.read_parquet(EXT_META, columns=['inchikey14', 'normalized_smiles', 'ionization_mode', 'precursor_mz', 'source_library'])
    ext = ext[~ext.source_library.astype(str).str.contains('NIST', case=False)].copy()
    ext['mode'] = np.where(ext.ionization_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
    extA = _ext_arrays(ext, 'precursor_mz', 'inchikey14', 'normalized_smiles', precs_by_mode)
    extA_keys_by_mode = ext.groupby('inchikey14')['mode'].agg(lambda x: set(x)).to_dict()
    mb = pd.read_parquet(MASSBANK, columns=['smiles', 'inchikey', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])
    mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna() & mb.exact_mass.notna()].copy()
    npk = [int(((np.asarray(a, float) > 0) & (np.asarray(b, float) > 0)).sum()) for a, b in zip(mb.mzs, mb.intensities)]
    mb = mb[np.asarray(npk) >= 3].drop(columns=['mzs', 'intensities'])
    mb['mode'] = np.where(mb.ion_mode.astype(str).str.lower().str.contains('pos'), 1, -1)
    mb['prec'] = mb.exact_mass.astype(float) + G.MB_PROTON * mb['mode']
    mb['k14'] = mb.inchikey.astype(str).str[:14]
    extB = _ext_arrays(mb, 'prec', 'k14', 'smiles', precs_by_mode)
    log(f'contexto: picos NP, grupos funcionales, ExtLib A {len(ext)} filas sin NIST ({ext.inchikey14.nunique()} estructuras), '
        f'MassBank B {len(mb)} filas ({mb.k14.nunique()} estructuras), {time.time() - t0:.1f}s')
    return dict(peaks=peaks, caps=caps, extA=extA, extB=extB, extA_keys_by_mode=extA_keys_by_mode, extB_keys=set(mb.k14),
                n_extA=len(ext), n_extB=len(mb))


def main():
    log(f'semilla {SEED}; salida {RUN_DIR}')
    npx = C.load_np()
    npx['row'] = npx.index
    ctx = build_context(npx)
    mol, spec = run_panel(npx, 'np_examples', ctx)
    np_sum = summarize(mol, spec, 'np')
    per_ad = per_adduct_molecules(npx, mol)
    centres = centre_scan(mol)
    sizes = C.subsample_sizes()
    log(f'submuestreo: espectros por molecula del visible, mediana {np.median(sizes)}')
    sub = subsample(npx, sizes, reps=200, seed=SEED)
    e180 = C.load_e180(seed=SEED)
    mol_e, spec_e = run_panel(e180, 'enveda180')
    e_sum = summarize(mol_e, spec_e, 'e180')
    dec = decide(np_sum, per_ad)
    metrics = dict(np_examples=np_sum, np_per_adduct_molecules=per_ad, mass_centre_scan_hidden=centres,
                   np_subsampled_hidden=sub, enveda180=e_sum, decision=dec, seed=SEED,
                   context=dict(extlib_A_rows_without_nist=ctx['n_extA'], massbank_B_rows=ctx['n_extB'],
                                visible_spectra_per_molecule_median=float(np.median(sizes))),
                   seconds=round(time.time() - T0, 1))
    mol.to_csv(RUN_DIR / 'molecules.csv', index=False)
    spec.to_csv(RUN_DIR / 'spectra.csv', index=False)
    mol_e.to_csv(RUN_DIR / 'molecules_e180.csv.gz', index=False)
    (RUN_DIR / 'metrics.json').write_text(json.dumps(metrics, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    log('decision: ' + json.dumps(dec, ensure_ascii=False, default=str))
    log('listo')


if __name__ == '__main__':
    main()
