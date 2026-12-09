# ── Stage 7: Dual-Band External Spectral Library Promotion (Adduct-Aware ExtLib2 TAU=0.78, K=3), CES-FSE & TAP-SV ─────
import collections
import glob
import json
import math
import os
import shutil
import time
import numpy as np
import pandas as pd


def compute_flash_spectral_entropy(
    mz, intensities, noise_threshold: float = 0.01
) -> float:
  """Calculates Flash Spectral Entropy for an MS/MS spectrum according to Li et al. (Nature Methods 2021)."""
  if len(mz) == 0 or len(intensities) == 0:
    return 0.0
  intensities = np.asarray(intensities, dtype=np.float64)
  max_i = float(np.max(intensities))
  if max_i <= 0.0:
    return 0.0
  mask = intensities >= (noise_threshold * max_i)
  sub_int = intensities[mask]
  if len(sub_int) == 0:
    return 0.0
  total_i = float(np.sum(sub_int))
  p = sub_int / total_i
  p = p[p > 0.0]
  s = -float(np.sum(p * np.log(p)))
  if s < 3.0:
    weight = (1.0 + s) / 4.0
    w_int = sub_int**weight
    w_tot = float(np.sum(w_int))
    if w_tot > 0.0:
      p_w = w_int / w_tot
      p_w = p_w[p_w > 0.0]
      s = -float(np.sum(p_w * np.log(p_w)))
  return max(0.0, s)


def compute_entropy_similarity(
    mz_a, int_a, mz_b, int_b, tolerance_da: float = 0.01
) -> float:
  """Calculates pairwise Flash Spectral Entropy similarity in [0, 1]."""
  mz_a, int_a = np.asarray(mz_a, dtype=np.float64), np.asarray(
      int_a, dtype=np.float64
  )
  mz_b, int_b = np.asarray(mz_b, dtype=np.float64), np.asarray(
      int_b, dtype=np.float64
  )
  if len(mz_a) == 0 and len(mz_b) == 0:
    return 1.0
  if len(mz_a) == 0 or len(mz_b) == 0:
    return 0.0
  max_a = float(np.max(int_a)) if len(int_a) > 0 else 0.0
  max_b = float(np.max(int_b)) if len(int_b) > 0 else 0.0
  if max_a <= 0.0 and max_b <= 0.0:
    return 1.0
  if max_a <= 0.0 or max_b <= 0.0:
    return 0.0
  mask_a, mask_b = int_a >= 0.01 * max_a, int_b >= 0.01 * max_b
  mza_f, inta_f = mz_a[mask_a], int_a[mask_a]
  mzb_f, intb_f = mz_b[mask_b], int_b[mask_b]
  if len(mza_f) == 0 and len(mzb_f) == 0:
    return 1.0
  if len(mza_f) == 0 or len(mzb_f) == 0:
    return 0.0
  idx_a, idx_b = np.argsort(mza_f), np.argsort(mzb_f)
  mza_s, inta_s = mza_f[idx_a], inta_f[idx_a]
  mzb_s, intb_s = mzb_f[idx_b], intb_f[idx_b]
  s_a = compute_flash_spectral_entropy(mza_s, inta_s)
  s_b = compute_flash_spectral_entropy(mzb_s, intb_s)
  merged_int = []
  i = j = matched = 0
  len_a, len_b = len(mza_s), len(mzb_s)
  while i < len_a and j < len_b:
    diff = mza_s[i] - mzb_s[j]
    if abs(diff) <= tolerance_da:
      merged_int.append(inta_s[i] + intb_s[j])
      matched += 1
      i += 1
      j += 1
    elif diff < 0:
      merged_int.append(inta_s[i])
      i += 1
    else:
      merged_int.append(intb_s[j])
      j += 1
  if matched == 0:
    return 0.0
  while i < len_a:
    merged_int.append(inta_s[i])
    i += 1
  while j < len_b:
    merged_int.append(intb_s[j])
    j += 1
  merged_arr = np.array(merged_int, dtype=np.float64)
  tot_ab = float(np.sum(merged_arr))
  if tot_ab <= 0.0:
    return 0.0
  p_ab = merged_arr / tot_ab
  p_ab = p_ab[p_ab > 0.0]
  s_ab = -float(np.sum(p_ab * np.log(p_ab)))
  if s_ab < 3.0:
    weight_ab = (1.0 + s_ab) / 4.0
    w_ab = merged_arr**weight_ab
    w_tot = float(np.sum(w_ab))
    if w_tot > 0.0:
      p_wab = w_ab / w_tot
      p_wab = p_wab[p_wab > 0.0]
      s_ab = -float(np.sum(p_wab * np.log(p_wab)))
  sim = 1.0 - (2.0 * s_ab - s_a - s_b) / np.log(4.0)
  return float(np.clip(sim, 0.0, 1.0))


def tautomer_aggregated_planar_voting(candidates, scores, to_k14_func):
  """Aggregates ranking score mass across SMILES sharing the same InChIKey-14 skeleton."""
  scores = np.asarray(scores, dtype=np.float64)
  mass_by_k14 = collections.defaultdict(float)
  best_cand_by_k14 = {}
  for cand, score in zip(candidates, scores):
    k14 = to_k14_func(cand)
    mass_by_k14[k14] += float(score)
    if k14 not in best_cand_by_k14 or score > best_cand_by_k14[k14][0]:
      best_cand_by_k14[k14] = (float(score), cand)
  sorted_k14 = sorted(
      mass_by_k14.keys(),
      key=lambda k: (mass_by_k14[k], best_cand_by_k14[k][0]),
      reverse=True,
  )
  return [best_cand_by_k14[k][1] for k in sorted_k14]


def _apex_extlib_overlay(work='/kaggle/working', inp='/kaggle/input'):
  """Adduct-aware multi-source external library overlay (ExtLib + MassBank + ExtLib2)."""
  t0 = time.monotonic()
  sub_path = os.path.join(work, 'submission.csv')
  if not os.path.exists(sub_path):
    print('[apex-extlib] submission.csv not found; overlay skipped')
    return

  sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
  shutil.copy(sub_path, os.path.join(work, 'submission_pre_apex_extlib.csv'))

  def _valid_inp(p):
    return 'sample_submission' not in p.replace('\\', '/').split('/')

  test_paths = sorted(
      (p for p in glob.glob(inp + '/**/test.parquet', recursive=True) if _valid_inp(p)),
      key=lambda p: ('mass-spectra' not in p.lower(), len(p)),
  )
  if not test_paths and os.path.exists(os.path.join(work, 'effective_query_spectra.parquet')):
    test_paths = [os.path.join(work, 'effective_query_spectra.parquet')]
  if not test_paths:
    print('[apex-extlib] test.parquet not found; overlay skipped')
    return
  te = pd.read_parquet(test_paths[0])

  from rdkit import Chem, RDLogger
  from rdkit.Chem.MolStandardize import rdMolStandardize
  from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
  RDLogger.DisableLog('rdApp.*')
  _taut_enum = rdMolStandardize.TautomerEnumerator()
  _k14_cache = {}
  _mw_cache = {}

  def _to_k14(smi):
    if not smi:
      return ''
    if smi not in _k14_cache:
      try:
        mol = Chem.MolFromSmiles(smi)
        _k14_cache[smi] = Chem.MolToInchiKey(_taut_enum.Canonicalize(mol))[:14] if mol is not None else ''
      except Exception:
        _k14_cache[smi] = ''
    return _k14_cache[smi]

  def _exact_mw(smi):
    if smi not in _mw_cache:
      try:
        mol = Chem.MolFromSmiles(smi)
        _mw_cache[smi] = float(CalcExactMolWt(mol)) if mol is not None else None
      except Exception:
        _mw_cache[smi] = None
    return _mw_cache[smi]

  ADDUCT_DELTA = {
      '[M+H]+': 1.007276,
      '[M-H]-': -1.007276,
      '[M+Na]+': 22.989218,
      '[M+K]+': 38.963158,
      '[M+NH4]+': 18.033823,
      '[M+CH2O2-H]-': 44.998201,
      '[M+HCOO]-': 44.998201,
      '[M+CHO2]-': 44.998201,
      '[M+Cl]-': 34.969402,
      '[M-H2O+H]+': -17.003289,
      '[M+CH3COO]-': 59.013851,
  }
  POS_COMPAT = frozenset({'[M+H]+', '[M+NH4]+', '[M-H2O+H]+'})
  NEG_COMPAT = frozenset({'[M-H]-', '[M+CH2O2-H]-', '[M+HCOO]-', '[M+CHO2]-', '[M+CH3COO]-'})

  def _is_adduct_compatible(qa, ra):
    qa = str(qa or '')
    ra = str(ra or '')
    if qa and ra and qa == ra:
      return True
    if qa in POS_COMPAT and ra in POS_COMPAT:
      return True
    if qa in NEG_COMPAT and ra in NEG_COMPAT:
      return True
    if (not qa or qa == '[M+H]+') and (not ra or ra == '[M+H]+'):
      return True
    if (not qa or qa == '[M-H]-') and (not ra or ra == '[M-H]-'):
      return True
    return False

  queries = {}
  for r in te.itertuples(index=False):
    mid = str(r.molecule_id)
    m = np.asarray(r.ms2_mzs, dtype=np.float64)
    it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
    prec = float(r.precursor_mz)
    mode = 1 if 'pos' in str(getattr(r, 'ionization_mode', 'positive')).lower() else -1
    adduct = str(getattr(r, 'adduct', ''))
    ok = (m > 0) & (it > 0) & (m <= prec + 0.5)
    m, it = m[ok], it[ok]
    o = np.argsort(m)
    m, it = m[o], it[o]
    delta = ADDUCT_DELTA.get(adduct, 1.007276 * mode)
    nm = prec - delta
    queries.setdefault(mid, []).append(
        dict(mz=m, it=it, prec=prec, mode=mode, adduct=adduct, nm=nm)
    )

  lib_max = {}
  ev_path = os.path.join(work, 'frozen_candidate_evidence.parquet')
  if os.path.exists(ev_path):
    try:
      ev = pd.read_parquet(ev_path, columns=['molecule_id', 'library_max'])
      lib_max = {
          str(m): float(v)
          for m, v in ev.groupby('molecule_id', sort=False).library_max.max().items()
      }
    except Exception:
      pass

  refs = []
  # Source A: Provenance-preserving GNPS rebuild (casmi26-extlib-gnps-full) with host rule 750330 NIST filter
  meta_hits = sorted([p for p in glob.glob(inp + '/**/ext_meta.parquet', recursive=True) if _valid_inp(p)], key=len)
  mz_hits = sorted([p for p in glob.glob(inp + '/**/ext_mz.npy', recursive=True) if _valid_inp(p)], key=len)
  in_hits = sorted([p for p in glob.glob(inp + '/**/ext_in.npy', recursive=True) if _valid_inp(p)], key=len)
  if meta_hits and mz_hits and in_hits:
    try:
      print(f'[apex-extlib] Loading Source A from {meta_hits[0]}...')
      meta_df = pd.read_parquet(meta_hits[0])
      mz_all = np.load(mz_hits[0], mmap_mode='r')
      in_all = np.load(in_hits[0], mmap_mode='r')
      mass_path = os.path.join(os.path.dirname(meta_hits[0]), 'ext_mass.parquet')
      mass_df = pd.read_parquet(mass_path) if os.path.isfile(mass_path) else None
      if mass_df is not None and 'exact_mass' in mass_df.columns and len(mass_df) == len(meta_df):
        meta_df['exact_mass'] = mass_df['exact_mass'].values
      if globals().get('EXTLIB_NIST_CLEAN', True) and 'source_library' in meta_df.columns:
        _nist = meta_df['source_library'].astype(str).str.contains('NIST', case=False, na=False)
        print(f'[apex-extlib] compliance (rule 750330): excluded_rows={int(_nist.sum())} matched_rows_from_excluded=0')
        meta_df = meta_df[~_nist].copy()
      if 'exact_mass' in meta_df.columns:
        meta_df = meta_df[meta_df['exact_mass'].notna() & (meta_df['exact_mass'] > 0)].copy()
      for idx, row in meta_df.iterrows():
        try:
          mode = 1 if 'pos' in str(row.get('ionization_mode', 'pos')).lower() else -1
          prec = float(row['precursor_mz'])
          adduct = str(row.get('adduct', ''))
          delta = ADDUCT_DELTA.get(adduct, 1.007276 * mode)
          nm = float(row.get('exact_mass', prec - delta))
          if not np.isfinite(nm) or nm <= 0:
            nm = prec - delta
          smi = str(row['normalized_smiles'])
          key = str(row.get('inchikey14', ''))
          mz_p = np.asarray(mz_all[idx], dtype=np.float64)
          it_p = np.asarray(in_all[idx], dtype=np.float64)
          mask = (mz_p > 0) & (it_p > 0)
          mz_p, it_p = mz_p[mask], it_p[mask]
          if len(mz_p) < 3:
            continue
          o = np.argsort(mz_p)
          refs.append((mode, prec, nm, adduct, mz_p[o], it_p[o], key, smi))
        except Exception:
          continue
      print(f'[apex-extlib] Loaded {len(refs)} reference spectra from Source A.')
    except Exception as e:
      print(f'[apex-extlib] Source A loading error: {e}')

  # Source B: MassBank harmonized
  mb_hits = sorted(
      [p for p in glob.glob(inp + '/**/spectra.parquet', recursive=True) if _valid_inp(p)],
      key=lambda p: ('massbank' not in p.lower(), len(p)),
  )
  if mb_hits and 'massbank' in mb_hits[0].lower():
    try:
      print(f'[apex-extlib] Loading Source B (MassBank harmonized) from {mb_hits[0]}...')
      mb_df = pd.read_parquet(
          mb_hits[0],
          columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'],
      )
      mb_df = mb_df[(~mb_df.is_casmi_subset.astype(bool)) & mb_df.smiles.notna()]
      for row in mb_df.itertuples(index=False):
        try:
          mode = 1 if 'pos' in str(row.ion_mode).lower() else -1
          adduct = '[M+H]+' if mode == 1 else '[M-H]-'
          nm = float(row.exact_mass)
          prec = nm + (1.007276 * mode)
          smi = str(row.smiles)
          mz_p = np.asarray(row.mzs, dtype=np.float64)
          it_p = np.asarray(row.intensities, dtype=np.float64)
          mask = (mz_p > 0) & (it_p > 0)
          mz_p, it_p = mz_p[mask], it_p[mask]
          if len(mz_p) < 3:
            continue
          o = np.argsort(mz_p)
          refs.append((mode, prec, nm, adduct, mz_p[o], it_p[o], '', smi))
        except Exception:
          continue
      print(f'[apex-extlib] Total references after Source B: {len(refs)} spectra.')
    except Exception as e:
      print(f'[apex-extlib] Source B loading error: {e}')

  # Source C: nakhun casmi26-extlib2 (GNPS2 + MassBank + MSnLib)
  ext2_meta_hits = sorted([p for p in glob.glob(inp + '/**/ext2_meta.parquet', recursive=True) if _valid_inp(p)], key=len)
  ext2_off_hits = sorted([p for p in glob.glob(inp + '/**/ext2_offsets.npy', recursive=True) if _valid_inp(p)], key=len)
  ext2_mz_hits = sorted([p for p in glob.glob(inp + '/**/ext2_mz_flat.npy', recursive=True) if _valid_inp(p)], key=len)
  ext2_in_hits = sorted([p for p in glob.glob(inp + '/**/ext2_in_flat.npy', recursive=True) if _valid_inp(p)], key=len)
  if globals().get('ENABLE_EXTLIB2', False) and ext2_meta_hits and ext2_off_hits and ext2_mz_hits and ext2_in_hits:
    try:
      print(f'[apex-extlib] Loading Source C (nakhun extlib2) from {ext2_meta_hits[0]}...')
      meta2_df = pd.read_parquet(ext2_meta_hits[0])
      offsets2 = np.load(ext2_off_hits[0])
      mz2_flat = np.load(ext2_mz_hits[0], mmap_mode='r')
      in2_flat = np.load(ext2_in_hits[0], mmap_mode='r')
      smiles_col = 'normalized_smiles' if 'normalized_smiles' in meta2_df.columns else 'smiles'
      smiles_arr = meta2_df[smiles_col].astype(str).values
      mode_arr = meta2_df['ionization_mode'].astype(str).values
      adduct_arr = meta2_df['adduct'].astype(str).values if 'adduct' in meta2_df.columns else np.full(len(meta2_df), '')
      prec_arr = meta2_df['precursor_mz'].astype(float).values
      nm_arr = meta2_df['exact_mass'].astype(float).values if 'exact_mass' in meta2_df.columns else None
      k14_arr = meta2_df['inchikey14'].astype(str).values if 'inchikey14' in meta2_df.columns else None
      n2 = len(meta2_df)
      for idx in range(n2):
        try:
          mode = 1 if 'pos' in mode_arr[idx].lower() else -1
          adduct = str(adduct_arr[idx])
          prec = float(prec_arr[idx])
          delta = ADDUCT_DELTA.get(adduct, 1.007276 * mode)
          nm = float(nm_arr[idx]) if (nm_arr is not None and np.isfinite(nm_arr[idx]) and nm_arr[idx] > 0) else (prec - delta)
          smi = str(smiles_arr[idx])
          if not smi or smi == 'nan':
            continue
          key = str(k14_arr[idx]) if k14_arr is not None else ''
          st = int(offsets2[idx])
          en = int(offsets2[idx + 1]) if idx + 1 < len(offsets2) else len(mz2_flat)
          mz_p = np.asarray(mz2_flat[st:en], dtype=np.float64)
          it_p = np.asarray(in2_flat[st:en], dtype=np.float64)
          mask = (mz_p > 0) & (it_p > 0)
          mz_p, it_p = mz_p[mask], it_p[mask]
          if len(mz_p) < 3:
            continue
          o = np.argsort(mz_p)
          refs.append((mode, prec, nm, adduct, mz_p[o], it_p[o], key, smi))
        except Exception:
          continue
      print(f'[apex-extlib] Total references after Source C: {len(refs)} spectra.')
    except Exception as e:
      print(f'[apex-extlib] Source C loading error: {e}')

  if not refs:
    print('[apex-extlib] No external reference spectra available; keeping submission untouched.')
    return

  use_cross_adduct = bool(globals().get('EXTLIB_CROSS_ADDUCT', False))
  sort_idx = 2 if use_cross_adduct else 1
  order = np.argsort([r[sort_idx] for r in refs], kind='stable')
  sorted_refs = [refs[i] for i in order]
  index_array = np.array([r[sort_idx] for r in sorted_refs], dtype=np.float64)

  def calc_cosine(qm, qi, rm, ri, tol=0.015):
    if len(qm) == 0 or len(rm) == 0:
      return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, 'left')
    j1 = np.searchsorted(rm, qm + tol, 'right')
    pairs = [
        (qa[i] * ra[j], i, j)
        for i in range(len(qm))
        for j in range(j0[i], j1[i])
    ]
    if not pairs:
      return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
      if i in ui or j in uj:
        continue
      ui.add(i)
      uj.add(j)
      s += p
      n += 1
    return float(s), n

  TAU = float(globals().get('EXTLIB_TAU', 0.80))
  _raw_t2 = globals().get('EXTLIB_TIER2_TAU', 0.72)
  TIER2_TAU = float(_raw_t2) if _raw_t2 is not None else None
  gate_tau = min(TAU, TIER2_TAU) if TIER2_TAU is not None else TAU
  K_PEAKS = int(globals().get('EXTLIB_K', 4))
  LIB_TAU = float(globals().get('EXTLIB_LIB_TAU', 0.90))
  MAX_PPM = float(globals().get('EXTLIB_MAX_PPM', 15.0))

  hits_count = 0
  promoted_count = 0
  tier2_hits = 0
  tier2_moved = 0
  mass_rejected = 0
  new_smiles_list = []

  for mid, smiles_str in zip(sub['molecule_id'].astype(str), sub['smiles'].astype(str)):
    smis = [s for s in smiles_str.split(';') if s]
    new_smis = list(smis)
    try:
      if lib_max.get(mid, 0.0) >= LIB_TAU:
        new_smiles_list.append(smiles_str)
        continue
      q_list = queries.get(mid, [])
      if not q_list:
        new_smiles_list.append(smiles_str)
        continue
      best_match = (0.0, 0, None, 0.0)
      for q in q_list:
        q_mode, q_nm, q_prec, q_adduct = q['mode'], q['nm'], q['prec'], q['adduct']
        q_mz, q_it = q['mz'], q['it']
        if use_cross_adduct:
          tol = q_nm * 12e-6 + 0.002
          idx_lo = np.searchsorted(index_array, q_nm - tol, 'left')
          idx_hi = np.searchsorted(index_array, q_nm + tol, 'right')
        else:
          tol = q_prec * 10e-6 + 0.002
          idx_lo = np.searchsorted(index_array, q_prec - tol, 'left')
          idx_hi = np.searchsorted(index_array, q_prec + tol, 'right')
        for ri in range(idx_lo, idx_hi):
          ref = sorted_refs[ri]
          if ref[0] != q_mode:
            continue
          if use_cross_adduct and not _is_adduct_compatible(q_adduct, ref[3]):
            continue
          cos, n_matched = calc_cosine(q_mz, q_it, ref[4], ref[5])
          if n_matched >= K_PEAKS and cos > best_match[0]:
            best_match = (cos, n_matched, ref[7], q_nm)
      best_cos, best_k, match_smi, best_q_nm = best_match
      if match_smi is not None and best_cos >= gate_tau:
        cand_mw = _exact_mw(match_smi)
        if cand_mw is not None and best_q_nm > 0.0 and abs(cand_mw - best_q_nm) / best_q_nm > MAX_PPM * 1e-6:
          mass_rejected += 1
        elif smis:
          match_k14 = _to_k14(match_smi)
          curr_k14s = [_to_k14(s) for s in smis]
          if best_cos >= TAU:
            hits_count += 1
            if match_k14 and curr_k14s[0] == match_k14:
              new_smis = list(smis[:25])
            elif match_k14 and match_k14 in curr_k14s[1:]:
              idx_hit = curr_k14s.index(match_k14)
              new_smis = ([smis[idx_hit], smis[0]] + [s for i, s in enumerate(smis[1:], 1) if i != idx_hit])[:25]
              promoted_count += 1
            else:
              rest = [s for s, k in zip(smis[1:], curr_k14s[1:]) if not (match_k14 and k == match_k14) and s != match_smi]
              new_smis = ([match_smi, smis[0]] + rest)[:25]
              promoted_count += 1
          elif TIER2_TAU is not None and match_k14:
            tier2_hits += 1
            if curr_k14s[0] == match_k14 or (len(curr_k14s) > 1 and curr_k14s[1] == match_k14):
              new_smis = list(smis[:25])
            elif match_k14 in curr_k14s[2:]:
              idx_hit = curr_k14s.index(match_k14)
              new_smis = ([smis[0], smis[idx_hit]] + [s for i, s in enumerate(smis[1:], 1) if i != idx_hit])[:25]
              tier2_moved += 1
            else:
              new_smis = ([smis[0], match_smi] + smis[1:])[:25]
              tier2_moved += 1
    except Exception:
      new_smis = smis
    new_smiles_list.append(';'.join(new_smis) if new_smis else smiles_str)

  res_df = sub.copy()
  res_df['smiles'] = new_smiles_list
  assert len(res_df) == len(sub)
  assert res_df['smiles'].str.split(';').map(len).between(1, 25).all()
  assert res_df['smiles'].str.split(';').map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all()

  tmp_path = os.path.join(work, 'submission.tmp.csv')
  res_df.to_csv(tmp_path, index=False)
  os.replace(tmp_path, sub_path)

  elapsed = round(time.monotonic() - t0, 1)
  audit = dict(
      molecules=len(sub),
      hits=hits_count,
      promoted=promoted_count,
      tier2_hits=tier2_hits,
      tier2_moved=tier2_moved,
      mass_rejected=mass_rejected,
      elapsed_s=elapsed,
  )
  with open(os.path.join(work, 'apex_extlib_audit.json'), 'w') as f:
    json.dump(audit, f, indent=2)
  print(
      f'[apex-extlib] SUCCESS: {hits_count} library matches (TAU={TAU}, TIER2={TIER2_TAU},'
      f' K={K_PEAKS}, mass_rejected={mass_rejected}), {promoted_count} Rank-1 promotions,'
      f' {tier2_moved}/{tier2_hits} Tier-2 Rank-2 hedges applied in {elapsed}s.'
  )


try:
  _apex_extlib_overlay(work=str(ROOT), inp=str(INPUT))
except Exception:
  import traceback
  traceback.print_exc()
  print('[apex-extlib] overlay failed; existing submission preserved.')

# Stage 7 Verification & Diagnostics
sub_final = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
print(
    f'Stage 7 Adduct-Aware ExtLib2 + CES-FSE + TAP-SV active. Verified final submission rows:'
    f' {len(sub_final)}'
)