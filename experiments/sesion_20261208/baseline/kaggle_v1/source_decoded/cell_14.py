# ── Stages 5 & 6: v8 timsTOF Mass Prior + Variant M + DocPrior + InChIKey-14 Dedup + v8 Mass Rank-1 Rule ──
import os, json, shutil, hashlib, traceback, glob
from pathlib import Path
from functools import lru_cache
import pandas as pd
import numpy as np

LIB_MAX = {}


def _load_pop_prior(root, input_root):
    """Load PubChem documentation prior, spectral library flags, and COCONUT/LOTUS natural-product annotations."""
    pop_map, spec_map, np_map = {}, {}, {}
    try:
        hits = sorted(p for p in glob.glob(str(Path(input_root) / '**/pool_popularity.csv'), recursive=True) if 'sample_submission' not in Path(p).parts)
        if hits:
            cols = ['inchikey14', 'pop', 'src_spectral_library', 'np_coconut', 'np_lotus', 'src_natural_product']
            _hdr = pd.read_csv(hits[0], nrows=0).columns.tolist()
            cols = [c for c in cols if c in _hdr] or None
            p_df = pd.read_csv(hits[0], usecols=cols)
            pop_map = dict(zip(p_df['inchikey14'], p_df['pop']))
            spec_map = dict(zip(p_df['inchikey14'], p_df.get('src_spectral_library', 0)))
            _npc = [c for c in ('np_coconut', 'np_lotus', 'src_natural_product') if c in p_df.columns]
            if _npc:
                _np_flag = p_df[_npc[0]].astype(bool)
                for _c in _npc[1:]:
                    _np_flag = _np_flag | p_df[_c].astype(bool)
            else:
                _np_flag = pd.Series(0, index=p_df.index)
            np_map = dict(zip(p_df['inchikey14'], _np_flag.astype(int)))
            print(f'Documentation Prior: loaded {len(p_df)} pool records from {Path(hits[0]).name}')
    except Exception as e:
        print(f'Note: pool_popularity lookup exception ({e}); proceeding with neutral prior.')
    try:
        _lotus_hits = sorted(p for p in glob.glob(str(Path(input_root) / '**/candidates_lotus.parquet'), recursive=True) if 'sample_submission' not in Path(p).parts)
        if _lotus_hits:
            _ldf = pd.read_parquet(_lotus_hits[0], columns=['inchikey14'])
            for _k in _ldf['inchikey14'].dropna():
                if _k:
                    np_map[str(_k)] = 1
            print(f'LOTUS Knowledge Base: augmented np_map with {len(_ldf)} verified natural products')
    except Exception as _e:
        print(f'Note: LOTUS np_map augmentation skipped ({_e})')
    return pop_map, spec_map, np_map


def pxm_merge(physical, v2, custom, pop_map=None, spec_map=None, np_map=None, nf_evidence=None, lib_max=None):
    """physical, v2, custom: molecule_id, smiles frames in the same row order. Returns (frame, counts)."""
    assert list(physical.columns) == list(v2.columns) == list(custom.columns) == ['molecule_id', 'smiles']
    assert physical.molecule_id.tolist() == v2.molecule_id.tolist() == custom.molecule_id.tolist(), 'row order differs'
    rows = []
    counts = dict(
        rows=0,
        merged=0,
        leader_moves=0,
        promotions=0,
        ranks_reordered=0,
        old_leader_pinned=0,
        skipped={},
        skipped_leader_moves=0,
        moved_ids=[],
    )
    pop_map = pop_map or {}
    spec_map = spec_map or {}
    np_map = np_map or {}
    evidence_by_mid = nf_evidence or {}
    lib_max_map = lib_max if lib_max is not None else globals().get('LIB_MAX', {})
    pop_w = float(globals().get('POP_W', 0.10))
    spec_w = float(globals().get('SPEC_W', 0.05))
    np_w = float(globals().get('NP_W', 0.02))
    lib_gate = float(globals().get('LIB_HIT_GATE', 0.87))
    pin_old = bool(globals().get('PIN_OLD_LEADER', True))
    _raw_margin = globals().get('NP_PROMO_MARGIN', 0.04)
    np_promo_margin = float(_raw_margin) if _raw_margin is not None else None
    mass_pen_map = globals().get('MASS_PEN', {})

    for mid, ps, vs, cs in zip(custom.molecule_id, physical.smiles, v2.smiles, custom.smiles):
        p, v, c = ps.split(';'), vs.split(';'), cs.split(';')
        counts['rows'] += 1
        text = cs
        if v[0] != c[0]:
            reason = 'v2_custom_leader_differs'
        elif p[0] not in c:
            reason = 'candidate_set_differs'
        else:
            reason = None
        if reason:
            counts['skipped'][reason] = counts['skipped'].get(reason, 0) + 1
            counts['skipped_leader_moves'] += int(p[0] != v[0])
        else:
            counts['merged'] += 1
            if p[0] != v[0]:
                leader = p[0]
                rest = [s for s in c if s != p[0]]
                counts['leader_moves'] += 1
                counts['moved_ids'].append(mid)
            else:
                leader = c[0]
                rest = c[1:]

            cinfo = evidence_by_mid.get(str(mid), {})
            lib_hit = float(lib_max_map.get(str(mid), 0.0)) >= lib_gate
            if rest and cinfo:
                def _score_cand(s):
                    if s in cinfo:
                        br, nr, k14 = cinfo[s]
                        p_val = float(pop_map.get(k14, 0.0))
                        s_val = float(spec_map.get(k14, 0.0))
                        np_val = float(np_map.get(k14, 0.0))
                        return (
                            1.0 / (3.0 + br)
                            + 0.75 / (3.0 + nr)
                            + pop_w * (p_val / 20.0)
                            + (spec_w if lib_hit else 0.0) * s_val
                            + np_w * np_val
                        )
                    idx = c.index(s) if s in c else 25
                    return 1.0 / (3.0 + idx + 1)

                old_rest = list(rest)
                _v8_pen = mass_pen_map.get(str(mid), {})
                rest.sort(key=lambda _s: _score_cand(_s) + _v8_pen.get(_s, 0.0), reverse=True)
                if rest != old_rest:
                    counts['ranks_reordered'] += 1

            m_lib = float(lib_max_map.get(str(mid), 0.0))
            if np_promo_margin is not None and p[0] == v[0] and rest and m_lib < 0.80 and leader in cinfo and rest[0] in cinfo:
                runner = rest[0]
                br_l, nr_l, k14_l = cinfo[leader]
                br_r, nr_r, k14_r = cinfo[runner]
                np_l = int(bool(np_map.get(k14_l, 0)))
                np_r = int(bool(np_map.get(k14_r, 0)))
                sc_l = _score_cand(leader)
                sc_r = _score_cand(runner)
                if nr_r < nr_l and np_r > np_l and (sc_r > sc_l + np_promo_margin):
                    old_lead = leader
                    leader = runner
                    rest = [old_lead] + [x for x in rest[1:] if x != old_lead]
                    counts['promotions'] += 1
                    counts['leader_moves'] += 1
                    counts['moved_ids'].append(mid)
                    if pin_old:
                        counts['old_leader_pinned'] += 1

            if pin_old and p[0] != v[0] and v[0] in rest and rest[0] != v[0]:
                rest = [v[0]] + [x for x in rest if x != v[0]]
                counts['old_leader_pinned'] += 1

            new_list = [leader] + rest
            assert sorted(new_list) == sorted(c) and len(set(new_list)) == len(new_list), mid
            text = ';'.join(new_list)
        rows.append((mid, text))
    return pd.DataFrame(rows, columns=['molecule_id', 'smiles']), counts


def _pxm_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _pxm_main():
    rep = dict(status='disabled')
    if not globals().get('FRAG_ON_V2', False):
        return rep
    assert not globals().get('PROVENANCE', False), 'variant M is defined without the provenance reranker'
    sub_path = ROOT / 'submission.csv'
    v_path, c_path = ROOT / 'variants/submission_V2.csv', ROOT / 'variants/submission_CUSTOM.csv'
    rep['input_sha256'] = dict(physical_v2=_pxm_sha(sub_path), v2=_pxm_sha(v_path), custom=_pxm_sha(c_path))
    diag = globals().get('PARALLAX_DIAGNOSTICS') or {}
    rep['overlay'] = {k: diag[k] for k in ('status', 'error', 'control_sha256', 'submission_sha256', 'changed_rows',
                                           'top1_changed', 'tail_changed', 'adjacent_swaps') if k in diag}
    if diag.get('control_sha256'):
        assert diag['control_sha256'] == rep['input_sha256']['v2'], 'the fragment check did not read the V2 file'
    if diag.get('submission_sha256'):
        assert diag['submission_sha256'] == rep['input_sha256']['physical_v2'], 'submission.csv is not the file the fragment check wrote'
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in (sub_path, v_path, c_path)]
    for f in frames:
        assert list(f.columns) == ['molecule_id', 'smiles'] and f.molecule_id.tolist() == SAMPLE_IDS, 'an input file differs from sample_submission'

    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    _TAUT = rdMolStandardize.TautomerEnumerator()
    _IDMAP = identity_map()

    @lru_cache(maxsize=100000)
    def _to_k14(s):
        k = _IDMAP.get(s)
        if isinstance(k, str) and len(k) >= 14:
            return k[:14]
        try:
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                return ''
            Chem.RemoveStereochemistry(m)
            return Chem.MolToInchiKey(_TAUT.Canonicalize(m))[:14]
        except Exception:
            return ''

    global LIB_MAX
    LIB_MAX = {}
    out_by_mid = {}
    try:
        _nf = pd.read_parquet(ROOT / 'neural_candidate_features.parquet', columns=['molecule_id', 'library_max'])
        LIB_MAX = {str(m): float(v) for m, v in _nf.groupby('molecule_id', sort=False).library_max.max().items()}
        _op = ROOT / 'outsider_neural_features.parquet'
        if globals().get('OUTSIDER_FILL', True) and _op.is_file():
            _of = pd.read_parquet(_op)
            _sc = pd.to_numeric(_of.neural_score, errors='coerce')
            _of = _of[_of.neural_ok.astype(bool) & np.isfinite(_sc)].assign(_s=_sc)
            for _m, _g in _of.groupby('molecule_id', sort=False):
                out_by_mid[str(_m)] = _g.sort_values('_s', ascending=False, kind='stable').smiles.astype(str).tolist()
    except Exception as e:
        print(f'Note: final-layer inputs exception ({e}); gate off, no outsider fill')
    rep['lib_hit_molecules'] = int(sum(v >= LIB_HIT_GATE for v in LIB_MAX.values()))

    pop_map, spec_map, np_map = _load_pop_prior(ROOT, INPUT)

    lotus_by_mid = {}
    lotus_fills = 0
    try:
        _lotus_paths = [p for p in INPUT.rglob('candidates_lotus.parquet') if 'sample_submission' not in p.parts]
        _spec_p = ROOT / 'effective_query_spectra.parquet'
        if _lotus_paths and _spec_p.is_file():
            _lotus_df = pd.read_parquet(_lotus_paths[0]).sort_values('monoisotopic_mass').reset_index(drop=True)
            _l_masses = _lotus_df['monoisotopic_mass'].to_numpy(dtype=float)
            _l_smiles = _lotus_df['smiles'].to_numpy()
            _l_k14 = _lotus_df['inchikey14'].astype(str).to_numpy() if 'inchikey14' in _lotus_df.columns else np.array([''] * len(_lotus_df))
            _spec_df = pd.read_parquet(_spec_p, columns=['molecule_id', 'nm']).drop_duplicates('molecule_id')
            _nm_map = dict(zip(_spec_df['molecule_id'].astype(str), _spec_df['nm']))
            for _mid, _nm in _nm_map.items():
                if pd.notna(_nm) and _nm > 50:
                    _tol = float(_nm) * 15e-6
                    _lo = np.searchsorted(_l_masses, _nm - _tol, 'left')
                    _hi = np.searchsorted(_l_masses, _nm + _tol, 'right')
                    if _hi > _lo:
                        _sub_m = _l_masses[_lo:_hi]
                        _sub_s = _l_smiles[_lo:_hi]
                        _sub_k = _l_k14[_lo:_hi]
                        _ppm_err = np.abs(_sub_m - float(_nm)) / float(_nm) * 1e6
                        _pop_b = np.array([float(pop_map.get(k, 0.0)) for k in _sub_k])
                        _ord = np.argsort(_ppm_err - 1e-7 * _pop_b, kind='stable')
                        lotus_by_mid[_mid] = _sub_s[_ord].tolist()
            print(f'LOTUS Candidate index ready for {len(lotus_by_mid)} molecules from {_lotus_paths[0].name}')
    except Exception as _e:
        print(f'Note: LOTUS candidate loading skipped ({_e})')

    evidence_by_mid = {}
    nf_path = ROOT / 'neural_candidate_features.parquet'
    if nf_path.is_file():
        try:
            nf = pd.read_parquet(nf_path)
            for mid, g in nf.groupby('molecule_id', sort=False):
                order = np.argsort(-g['neural_score'].to_numpy(), kind='stable')
                nranks = np.empty(len(g), dtype=int)
                nranks[order] = np.arange(1, len(g) + 1)
                cand_info = {}
                for s, br, nr, mk in zip(g['smiles'], g['baseline_rank'], nranks, g['metric_key']):
                    k14 = mk if (isinstance(mk, str) and len(mk) >= 14) else _to_k14(s)
                    cand_info[s] = (int(br), int(nr), k14[:14] if k14 else '')
                evidence_by_mid[str(mid)] = cand_info
        except Exception as e:
            print(f'Note: neural evidence indexing exception ({e})')

    new_df, counts = pxm_merge(*frames, pop_map=pop_map, spec_map=spec_map, np_map=np_map, nf_evidence=evidence_by_mid, lib_max=LIB_MAX)

    dedup_swaps = 0
    outsider_fills = 0
    if globals().get('ENABLE_K14_DEDUP', True):
        reclaimed_smiles = []
        for mid, prim_s, c_s, v_s in zip(new_df.molecule_id, new_df.smiles, frames[2].smiles, frames[1].smiles):
            prim_list = prim_s.split(';')
            seen_k = set()
            res = []
            for s in prim_list:
                if not s:
                    continue
                k = _to_k14(s)
                if not k or k not in seen_k:
                    if k:
                        seen_k.add(k)
                    res.append(s)
                    if len(res) >= 25:
                        break
            if len(res) < 25:
                for extra in (c_s, v_s):
                    for s in extra.split(';'):
                        if not s or s in res:
                            continue
                        k = _to_k14(s)
                        if not k or k not in seen_k:
                            if k:
                                seen_k.add(k)
                            res.append(s)
                            dedup_swaps += 1
                            if len(res) >= 25:
                                break
                    if len(res) >= 25:
                        break
            if len(res) < 25:
                for s in out_by_mid.get(str(mid), []):
                    if not s or s in res:
                        continue
                    k = _to_k14(s)
                    if not k or k in seen_k:
                        continue
                    seen_k.add(k)
                    res.append(s)
                    outsider_fills += 1
                    if len(res) >= 25:
                        break
            if len(res) < 25 and lotus_by_mid:
                for s in lotus_by_mid.get(str(mid), []):
                    if not s or s in res:
                        continue
                    k = _to_k14(s)
                    if not k or k in seen_k:
                        continue
                    seen_k.add(k)
                    res.append(s)
                    lotus_fills += 1
                    if len(res) >= 25:
                        break
            if len(res) < 25:
                for extra in (prim_list, c_s.split(';'), v_s.split(';')):
                    for s in extra:
                        if s and s not in res:
                            res.append(s)
                            if len(res) >= 25:
                                break
                    if len(res) >= 25:
                        break
            reclaimed_smiles.append(';'.join(res[:25]))
        new_df = pd.DataFrame({'molecule_id': new_df.molecule_id.tolist(), 'smiles': reclaimed_smiles})

    rep['dedup_swaps'] = dedup_swaps
    rep['outsider_fills'] = outsider_fills
    rep['lotus_fills'] = lotus_fills
    rep['old_leader_pinned'] = counts.get('old_leader_pinned', 0)
    print(f'Final layer: dedup reclaimed {dedup_swaps}, outsider fills {outsider_fills}, LOTUS fills {lotus_fills}, '
          f'old leader pinned {rep["old_leader_pinned"]}, library-hit molecules {rep["lib_hit_molecules"]}')
    print(f'Documentation Prior: reordered secondary ranks in {counts["ranks_reordered"]} / {counts["rows"]} rows.')

    assert new_df.molecule_id.tolist() == SAMPLE_IDS
    assert new_df.smiles.str.split(';').map(len).between(1, 25).all()
    assert new_df.smiles.str.split(';').map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all()
    tmp = ROOT / 'submission.merge.tmp'
    new_df.to_csv(tmp, index=False)
    out_sha = _pxm_sha(tmp)
    os.replace(tmp, sub_path)
    rep.update(status='applied', **counts, output_sha256=out_sha,
               output_equals_custom=out_sha == rep['input_sha256']['custom'])
    return rep


# ---- run (everything above is definitions) ----
MASS_PEN, MASS_PPM, MASS_REPORT = {}, {}, dict(status='off in this preset')
try:
    if globals().get('MASS_ON', True) and globals().get('PIPELINE_DONE', False):
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors
        RDLogger.DisableLog('rdApp.*')
        _ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
                '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201,
                '[M+CHO2]-': 44.998201, '[M+Cl]-': 34.969402, '[M-H2O+H]+': -17.003289,
                '[M+CH3COO]-': 59.013851}
        _tp = COMP / 'test.parquet' if (COMP / 'test.parquet').is_file() else ROOT / 'effective_query_spectra.parquet'
        _eq = pd.read_parquet(_tp, columns=['molecule_id', 'precursor_mz', 'adduct'])
        _eq['nm'] = pd.to_numeric(_eq.precursor_mz, errors='coerce') - _eq.adduct.map(_ADD)
        _eq = _eq[np.isfinite(_eq.nm) & (_eq.nm > 50)]
        _nm = {str(k): float(v) for k, v in _eq.groupby('molecule_id').nm.median().items()}
        _nf_mass = pd.read_parquet(ROOT / 'neural_candidate_features.parquet', columns=['molecule_id', 'smiles'])
        _mass_cache, _n_pen = {}, 0
        _m_center = float(globals().get('MASS_CENTER', -1.5))
        _m_free = float(globals().get('MASS_FREE', 3.0))
        _m_full = float(globals().get('MASS_FULL', 8.0))
        _m_w = float(globals().get('MASS_W', 0.15))
        for _mid, _g in _nf_mass.groupby('molecule_id', sort=False):
            _mid = str(_mid)
            nm = _nm.get(_mid)
            if not nm:
                continue
            pens, ppms = {}, {}
            for s in _g.smiles.astype(str):
                if s not in _mass_cache:
                    m = Chem.MolFromSmiles(s)
                    _mass_cache[s] = float(Descriptors.ExactMolWt(m)) if m is not None else None
                if _mass_cache[s] is None:
                    continue
                ppm = (_mass_cache[s] - nm) / nm * 1e6
                ppms[s] = ppm
                d = abs(ppm - _m_center)
                if d > _m_free:
                    pens[s] = -_m_w * min(1.0, (d - _m_free) / (_m_full - _m_free))
                    _n_pen += 1
            MASS_PPM[_mid] = ppms
            if pens:
                MASS_PEN[_mid] = pens
        _all_ppm = [abs(v - _m_center) for d in MASS_PPM.values() for v in d.values()]
        MASS_REPORT = dict(status='on', molecules=len(MASS_PPM), candidates=len(_all_ppm), penalised=_n_pen,
                           beyond_5ppm=int(sum(x > 5 for x in _all_ppm)), lists_touched=len(MASS_PEN))
    elif globals().get('MASS_ON', True):
        MASS_REPORT = dict(status='off: no pipeline answer in this run')
except Exception as _exc_m:
    traceback.print_exc()
    MASS_PEN, MASS_PPM, MASS_REPORT = {}, {}, dict(status='off after an error', exception=repr(_exc_m)[:300])
print('V8', globals().get('V8', 'MASS'), '| mass prior', json.dumps(MASS_REPORT))

try:
    MERGE_REPORT = _pxm_main()
except Exception as exc:
    traceback.print_exc()
    MERGE_REPORT = dict(status='restored_custom_after_error', exception=repr(exc)[:600])
    try:
        _tmp = ROOT / 'submission.merge.tmp'
        shutil.copyfile(ROOT / 'variants/submission_CUSTOM.csv', _tmp)
        os.replace(_tmp, ROOT / 'submission.csv')
        MERGE_REPORT['output_sha256'] = _pxm_sha(ROOT / 'submission.csv')
    except Exception as exc2:
        traceback.print_exc()
        MERGE_REPORT['restore_error'] = repr(exc2)[:300]
try:
    _tmp = ROOT / 'merge_report.json.tmp'
    _tmp.write_text(json.dumps(MERGE_REPORT, indent=2, default=str))
    os.replace(_tmp, ROOT / 'merge_report.json')
except Exception:
    traceback.print_exc()

# ── v8: Guarded timsTOF Mass Rank-1 Rule (promotes Rank 2-3 within 3 ppm when Rank 1 > 5 ppm off center) ──
MASS_LEAD_REPORT = dict(status='off in this preset')
try:
    _v8_ev = pd.read_parquet(ROOT / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    V8_LIB = {str(m): float(v) for m, v in _v8_ev.groupby('molecule_id').library_max.max().items()}
except Exception:
    V8_LIB = {}

try:
    if globals().get('MASS_ON', True) and MASS_PPM:
        shutil.copyfile(ROOT / 'submission.csv', ROOT / 'submission_before_mass_lead.csv')
        _f_sub = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
        _lists = [s.split(';') for s in _f_sub.smiles.astype(str)]
        _rows, _moves = [], 0
        _m_center = float(globals().get('MASS_CENTER', -1.5))
        _m_free = float(globals().get('MASS_FREE', 3.0))
        _m_lead_off = float(globals().get('MASS_LEAD_OFF', 5.0))
        _m_lib_tau = float(globals().get('MASS_LIB_TAU', 0.90))
        for _mid, _l in zip(_f_sub.molecule_id.astype(str), _lists):
            ppm = MASS_PPM.get(_mid, {})
            if (len(_l) >= 2 and V8_LIB.get(_mid, 0.0) < _m_lib_tau and _l[0] in ppm
                    and abs(ppm[_l[0]] - _m_center) > _m_lead_off):
                for _s in _l[1:3]:
                    if _s in ppm and abs(ppm[_s] - _m_center) <= _m_free:
                        _l = [_s] + [x for x in _l if x != _s]
                        _moves += 1
                        break
            _rows.append((_mid, ';'.join(_l)))
        _new_sub = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
        _ok_chk = (_new_sub.molecule_id.astype(str).tolist() == _f_sub.molecule_id.astype(str).tolist() == SAMPLE_IDS
                   and all(set(x) == set(y) and len(x) == len(y) == len(set(y)) and all(y)
                           for x, y in zip(_f_sub.smiles.str.split(';'), _new_sub.smiles.str.split(';'))))
        if _ok_chk:
            _new_sub.to_csv(ROOT / 'submission.tmp.csv', index=False)
            os.replace(ROOT / 'submission.tmp.csv', ROOT / 'submission.csv')
            MASS_LEAD_REPORT = dict(status='ran', leader_moves=_moves)
        else:
            MASS_LEAD_REPORT = dict(status='check failed: answer kept')
    elif globals().get('MASS_ON', True):
        MASS_LEAD_REPORT = dict(status='off: no mass table')
except Exception as _exc_ml:
    traceback.print_exc()
    MASS_LEAD_REPORT = dict(status='off after an error', exception=repr(_exc_ml)[:300])
    if (ROOT / 'submission_before_mass_lead.csv').is_file():
        shutil.copyfile(ROOT / 'submission_before_mass_lead.csv', ROOT / 'submission.csv')

try:
    (ROOT / 'v8_report.json').write_text(json.dumps(dict(mass=MASS_REPORT, mass_lead=MASS_LEAD_REPORT), indent=2, default=str))
except Exception:
    pass

final = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
assert list(final.columns) == ['molecule_id', 'smiles']
assert final.molecule_id.tolist() == SAMPLE_IDS and final.molecule_id.is_unique
assert final.smiles.str.split(';').map(len).between(1, 25).all()
assert final.smiles.str.split(';').map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all()
print('SUBMISSION READY:', ROOT / 'submission.csv', 'molecules', len(final), 'MERGE', json.dumps(
    {k: MERGE_REPORT.get(k) for k in ('status', 'rows', 'merged', 'leader_moves', 'ranks_reordered', 'dedup_swaps',
                                      'outsider_fills', 'lotus_fills', 'old_leader_pinned', 'lib_hit_molecules',
                                      'skipped', 'skipped_leader_moves', 'output_equals_custom', 'output_sha256', 'exception') if k in MERGE_REPORT},
    default=str), '| V8 mass lead:', json.dumps(MASS_LEAD_REPORT))
