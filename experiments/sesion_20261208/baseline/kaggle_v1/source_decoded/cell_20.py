# ── Stage 7b: FR 3-25 Learned Fragment Graph Re-Ranker (Ranks 3-25, Ranks 1-2 Locked) ───────────
import csv as _f3_csv, glob as _f3_glob, hashlib as _f3_hashlib, importlib.util as _f3_ilu, json as _f3_json
import math as _f3_math, os as _f3_os, shutil as _f3_shutil, sys as _f3_sys, tempfile as _f3_tempfile, time as _f3_time
import traceback as _f3_tb
from collections import Counter as _F3_Counter
from pathlib import Path as _F3_Path
import numpy as _f3_np
import pandas as _f3_pd

_F3_VERSION = '1.0.1'
_F3_W = float(globals().get('FR325_W', 3.0))
_F3_MAX_W = max(1.0, _F3_W)
_F3_KEEP = 2                    # parent ranks 1 and 2 never move
_F3_MIN_PEAKS = 3               # merged peaks needed before FR may reorder
_F3_MAX_CAND = 25
_F3_BUDGET_S = float(globals().get('FR325_BUDGET_S', 2400.0))
_F3_SESSION_S = float(globals().get('FR325_SESSION_S', 8.4 * 3600))
_F3_DATASET_SLUG = 'casmi26-fr3to25-clean'
_F3_PIN = {
    'fragfeat.py': '7b54023d89617fafebbd052e500dba30a7825d8e6893e8bf6567fe11ab7f8ecf',
    'model.py': 'b6276a285903181455df40bfe1215788f31f3ed6466066152efa68d2f21f596d',
}
_F3_MODELS = (
    ('fr_model.pt', '4888123625bfff8b56ee631b4048a402c5620ab5e7d403132de39814687443df'),
)


def _f3_is_excluded_input(path_val):
    """Explicitly ignore any sample_submission directory when scanning /kaggle/input/."""
    parts = _F3_Path(str(path_val)).parts
    return 'sample_submission' in parts


def _f3_sha(path):
    h = _f3_hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _f3_find_assets(inp):
    """Locate the pinned casmi26-fr3to25-clean asset folder under /kaggle/input."""
    inp_path = _F3_Path(inp)
    first = _F3_MODELS[0][0]
    fixed = [inp_path / 'datasets/taeyangg4' / _F3_DATASET_SLUG, inp_path / _F3_DATASET_SLUG]
    cands = [p for p in fixed if not _f3_is_excluded_input(p) and (p / first).is_file()]
    cands += sorted(
        _F3_Path(p).parent
        for p in _f3_glob.glob(str(inp_path / '**' / first), recursive=True)
        if not _f3_is_excluded_input(p)
    )
    need = list(_F3_PIN.items()) + [tuple(x) for x in _F3_MODELS]
    for d in cands:
        if all((d / n).is_file() and _f3_sha(d / n) == s for n, s in need):
            return d
    raise FileNotFoundError('fr3to25: no input folder with the pinned fragfeat.py, model.py and fr_model.pt')


def _f3_load(asset_dir, device='cpu'):
    """Import pinned fragfeat/model into an isolated temp folder and load SHA-256 verified weights."""
    import torch
    code = _F3_Path(_f3_tempfile.mkdtemp(prefix='fr3to25_code_'))
    mods = {}
    for n in ('fragfeat.py', 'model.py'):
        _f3_shutil.copyfile(_F3_Path(asset_dir) / n, code / n)
        assert _f3_sha(code / n) == _F3_PIN[n], n
        name = 'fr3to25_' + n[:-3]
        spec = _f3_ilu.spec_from_file_location(name, code / n)
        m = _f3_ilu.module_from_spec(spec)
        _f3_sys.modules[name] = m
        spec.loader.exec_module(m)
        mods[n[:-3]] = m
    ff, md = mods['fragfeat'], mods['model']
    if not ff.HAVE_NUMBA:
        raise RuntimeError('fr3to25: numba unavailable (pure-Python fragment enumeration is too slow)')
    nets, info = [], []
    for n, s in _F3_MODELS:
        p = _F3_Path(asset_dir) / n
        assert _f3_sha(p) == s, n
        ck = torch.load(p, map_location='cpu', weights_only=True)
        a = ck.get('args', {})
        net = md.FRNet(d=int(a.get('d', 128)), layers=int(a.get('layers', 5)), no_frag=bool(a.get('no_frag', False)))
        net.load_state_dict(ck['state'])
        net.to(device).eval()
        nets.append(net)
        info.append(dict(file=n, seed=a.get('seed'), epoch=ck.get('ep'), params=int(sum(q.numel() for q in net.parameters()))))
    assert ff.warmup(), 'fr3to25: fragfeat warmup failed'
    return ff, nets, dict(models=info, n_models=len(nets), code_dir=str(code))


def _f3_spectra(test_df):
    """Map molecule_id -> list of spectrum dicts formatted for fragfeat.merge_spectra."""
    out = {}
    for r in test_df.itertuples(index=False):
        add = str(r.adduct)
        ion = str(getattr(r, 'ionization_mode', '') or '').lower()
        mode = 1 if ion.startswith('pos') else (-1 if ion.startswith('neg') else (1 if add.endswith('+') else -1))
        out.setdefault(str(r.molecule_id), []).append(dict(
            mz=_f3_np.asarray(r.ms2_mzs, _f3_np.float64),
            it=_f3_np.asarray(r.ms2_normalized_intensities, _f3_np.float64),
            adduct=add,
            mode=mode,
            prec=float(r.precursor_mz),
        ))
    return out


def _f3_batch(feats, device='cpu'):
    """Pack candidate fragment graphs into a single FRNet batch tensor dict."""
    import torch
    fs = [f for f in feats if f is not None]
    nn_ = _f3_np.array([f['node_cat'].shape[0] for f in fs], dtype=_f3_np.int32)
    ne = _f3_np.array([f['edge'].shape[0] for f in fs], dtype=_f3_np.int32)
    npk = _f3_np.array([f['peak_x'].shape[0] for f in fs], dtype=_f3_np.int32)
    node_shift = _f3_np.concatenate([[0], _f3_np.cumsum(nn_)[:-1]])
    edge = _f3_np.concatenate([f['edge'] for f in fs], axis=0).astype(_f3_np.int64)
    edge = edge + _f3_np.repeat(node_shift, ne)[:, None]
    P = int(npk.max())
    peak_x = _f3_np.zeros((len(fs), P, 7), dtype=_f3_np.float32)
    peak_mask = _f3_np.zeros((len(fs), P), dtype=bool)
    rr = _f3_np.repeat(_f3_np.arange(len(fs)), npk)
    cc = _f3_np.arange(int(npk.sum())) - _f3_np.repeat(_f3_np.concatenate([[0], _f3_np.cumsum(npk[:-1])]), npk)
    peak_x[rr, cc] = _f3_np.concatenate([f['peak_x'] for f in fs], axis=0)
    peak_mask[rr, cc] = True

    def t(a, dt=torch.float32):
        return torch.as_tensor(_f3_np.ascontiguousarray(a)).to(device, dt)

    return dict(
        node_cat=t(_f3_np.concatenate([f['node_cat'] for f in fs]).astype(_f3_np.int64), torch.long),
        node_x=t(_f3_np.concatenate([f['node_x'] for f in fs]).astype(_f3_np.float32)),
        edge=t(edge, torch.long),
        edge_cat=t(_f3_np.concatenate([f['edge_cat'] for f in fs]).astype(_f3_np.int64), torch.long),
        edge_x=t(_f3_np.concatenate([f['edge_x'] for f in fs]).astype(_f3_np.float32)),
        peak_x=t(peak_x),
        peak_mask=t(peak_mask, torch.bool),
        glob_x=t(_f3_np.stack([f['glob_x'] for f in fs]).astype(_f3_np.float32)),
        graph=t(_f3_np.repeat(_f3_np.arange(len(fs)), nn_).astype(_f3_np.int64), torch.long),
        n_graphs=len(fs),
    )


def _f3_score_list(ff, nets, spectra, smiles_list, device='cpu'):
    """Compute per-model FRNet logits aligned with smiles_list."""
    import torch
    out = [[float('nan')] * len(smiles_list) for _ in nets]
    spec = ff.merge_spectra(spectra) if spectra else None
    npk = 0 if spec is None else int(len(spec['mz']))
    if spec is None or npk < _F3_MIN_PEAKS:
        return out, npk, 0
    qtab = ff.query_table(spec)
    feats, errs = [], 0
    for s in smiles_list:
        try:
            feats.append(ff.featurize(spec, qtab, s) if isinstance(s, str) and s else None)
        except Exception:
            feats.append(None)
            errs += 1
    pos = [i for i, f in enumerate(feats) if f is not None]
    if not pos:
        return out, npk, errs
    with torch.no_grad():
        b = _f3_batch(feats, device)
        for k, net in enumerate(nets):
            logits = net(b).float().cpu().numpy()
            for i, v in zip(pos, logits):
                out[k][i] = float(v) if _f3_math.isfinite(float(v)) else float('nan')
    return out, npk, errs


def _f3_z(scores):
    """Within-list population z-score over finite values (std < 1e-8 -> 0)."""
    sc = _f3_np.array([float(s) for s in scores], dtype=_f3_np.float64)
    ok = ~_f3_np.isnan(sc)
    z = _f3_np.full_like(sc, _f3_np.nan)
    if ok.any():
        v = sc[ok]
        mu, sd = float(_f3_np.mean(v)), float(_f3_np.std(v))
        z[ok] = 0.0 if sd < 1e-8 else (v - mu) / sd
    return z


def _f3_ens(per_model):
    """Raw logits for 1 model; mean finite z-score across multiple models."""
    if len(per_model) == 1:
        return [float(x) for x in per_model[0]]
    zs = _f3_np.vstack([_f3_z(s) for s in per_model])
    ok = ~_f3_np.isnan(zs)
    cnt = ok.sum(0)
    tot = _f3_np.where(ok, zs, 0.0).sum(0)
    return [float(t / c) if c > 0 else float('nan') for t, c in zip(tot, cnt)]


def _f3_blend(lst, scores, w, clamp=True):
    """Lock Ranks 1-2; re-order Ranks 3..n by -rank + w * z (stable tie-break)."""
    w = float(max(0.0, min(_F3_MAX_W, w))) if clamp else float(w)
    if len(lst) <= _F3_KEEP + 1:
        return list(lst)
    sc = _f3_np.array([float(s) for s in scores[:len(lst)]], dtype=_f3_np.float64)
    ok = ~_f3_np.isnan(sc)
    if not ok.any():
        return list(lst)
    z = _f3_np.zeros_like(sc)
    v = sc[ok]
    mu, sd = float(_f3_np.mean(v)), float(_f3_np.std(v))
    z[ok] = 0.0 if sd < 1e-8 else (v - mu) / sd
    tail = [(-float(j + 1) + w * float(z[j]), j) for j in range(_F3_KEEP, len(lst))]
    tail.sort(key=lambda x: x[0], reverse=True)
    return list(lst[:_F3_KEEP]) + [lst[j] for _k, j in tail]


def _f3_same(old, new):
    return (
        len(new) == len(old)
        and new[:_F3_KEEP] == old[:_F3_KEEP]
        and _F3_Counter(new) == _F3_Counter(old)
        and len(new) <= _F3_MAX_CAND
    )


def _f3_read(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(_f3_csv.DictReader(f))
    assert rows and list(rows[0]) == ['molecule_id', 'smiles'], 'fr3to25: unexpected submission columns'
    ids = [r['molecule_id'] for r in rows]
    assert len(ids) == len(set(ids)), 'fr3to25: duplicate molecule_id'
    return ids, {r['molecule_id']: r['smiles'] for r in rows}


def _f3_write(path, ids, lists):
    tmp = str(path) + '.fr'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        wr = _f3_csv.writer(f, lineterminator='\n')
        wr.writerow(['molecule_id', 'smiles'])
        for m in ids:
            wr.writerow([m, lists[m]])
    _f3_os.replace(tmp, path)


def _f3_rerank(ids, raw, spectra, ff, nets, w, budget_s=_F3_BUDGET_S, device='cpu', score_store=None):
    """Apply FR 3-25 fragment re-ranking across molecules within wall-clock budget."""
    t0 = _f3_time.monotonic()
    out, n = {}, _F3_Counter()
    for m in ids:
        lst = raw[m].split(';')
        out[m] = raw[m]
        if _f3_time.monotonic() - t0 > budget_s:
            n['skipped_budget'] += 1
            continue
        if len(lst) <= _F3_KEEP + 1 or not all(lst):
            n['skipped_short_or_empty'] += 1
            continue
        try:
            per, npk, errs = _f3_score_list(ff, nets, spectra.get(m), lst, device)
            n['feature_errors'] += errs
            if score_store is not None:
                score_store[m] = per
            sc = _f3_ens(per)
            if not any(_f3_math.isfinite(x) for x in sc):
                n['skipped_no_scores' if npk >= _F3_MIN_PEAKS else 'skipped_few_peaks'] += 1
                continue
            new = _f3_blend(lst, sc, w)
            if not _f3_same(lst, new):
                n['check_failed'] += 1
                continue
            n['scored'] += 1
            if new != lst:
                n['changed'] += 1
                n['moved_candidates'] += sum(a != b for a, b in zip(lst, new))
                n['rank3_changed'] += int(new[_F3_KEEP] != lst[_F3_KEEP])
                out[m] = ';'.join(new)
        except Exception:
            n['molecule_errors'] += 1
    n['seconds'] = round(_f3_time.monotonic() - t0, 1)
    return out, dict(n)


def _f3_selftest(ff=None, nets=None):
    """Deterministic unit checks for Rank 1-2 lock, blend ordering, and multiset invariants."""
    nan = float('nan')
    lst = ['L', 'a', 'b', 'c', 'd', 'e']
    assert _f3_blend(lst, [0.0] * 6, 3.0) == lst
    assert _f3_blend(lst, [nan] * 6, 3.0) == lst
    assert _f3_blend(lst, [0, 9, -9, 1, 2, 3], 0.0) == lst
    assert _f3_blend(lst, [0, -3.0, 3.0, 0, 0, 0], 3.0)[:2] == ['L', 'a']
    up = _f3_blend(lst, [9.0, -1, -1, -1, -1, 5.0], 3.0, clamp=False)
    assert up == ['L', 'a', 'e', 'b', 'c', 'd'], up
    lo = _f3_blend(lst, [9.0, -1, -1, -1, -1, 5.0], 1.0, clamp=False)
    assert lo == ['L', 'a', 'b', 'c', 'e', 'd'], lo
    st = _f3_blend(['L', 'a', 'b', 'c', 'd'], [0, 5.0, nan, 1.0, 1.0], 3.0)
    assert st[:2] == ['L', 'a'] and sorted(st) == sorted(['L', 'a', 'b', 'c', 'd']), st
    assert _f3_blend(['L', 'a', 'b'], [0, 1, 9], 3.0) == ['L', 'a', 'b']
    big = _f3_blend(lst, [9.0, -1, -1, -1, -1, 5.0], 50.0, clamp=True)
    assert big == _f3_blend(lst, [9.0, -1, -1, -1, -1, 5.0], _F3_MAX_W, clamp=False), big
    assert _f3_same(lst, up) and not _f3_same(lst, ['a', 'L', 'b', 'c', 'd', 'e'])
    assert not _f3_same(lst, ['L', 'b', 'a', 'c', 'd', 'e'])
    v = [0.3, -1.0, 2.0, nan, 0.5, -0.2]
    assert _f3_ens([v])[:3] == v[:3] and _f3_math.isnan(_f3_ens([v])[3])
    res = dict(lock_checks='passed', blend_checks='passed', max_w=_F3_MAX_W, keep=_F3_KEEP)
    if ff is not None and nets is not None:
        spec = [dict(
            mz=_f3_np.array([77.0386, 105.0335, 121.0284]),
            it=_f3_np.array([0.4, 1.0, 0.6]),
            adduct='[M+H]+',
            mode=1,
            prec=167.0703,
        )]
        per, npk, errs = _f3_score_list(ff, nets, spec, ['COC(=O)c1ccccc1O', 'CCOC(=O)c1ccccc1', 'CC(=O)Oc1ccccc1'])
        assert npk == 3 and errs == 0 and len(per) == len(nets) and all(_f3_math.isfinite(x) for sc in per for x in sc)
        res['toy_scores'] = [[round(x, 4) for x in sc] for sc in per]
    return res


def _f3_locate_test_parquet(inp):
    hits = sorted(
        (p for p in _f3_glob.glob(str(_F3_Path(inp) / '**/test.parquet'), recursive=True)
         if not _f3_is_excluded_input(p)),
        key=lambda p: ('mass-spectra' not in p.lower(), len(p)),
    )
    if not hits:
        raise FileNotFoundError('fr3to25: test.parquet not found under /kaggle/input')
    return _F3_Path(hits[0])


def _f3_run_stage():
    """Run Stage 7b FR 3-25 fragment re-ranking with fail-closed atomic replacement."""
    audit = dict(
        item='Stage 7b FR 3-25 fragment re-ranker (taeyangg4/casmi26-fr3to25-clean, ranks 1-2 locked)',
        cell_version=_F3_VERSION,
        w=_F3_W,
        keep=_F3_KEEP,
        n_models=len(_F3_MODELS),
        status='not started',
    )
    if not globals().get('ENABLE_FR325', True):
        audit['status'] = 'disabled by ENABLE_FR325'
        print('[fr3to25] disabled by ENABLE_FR325; v26 pipeline preserved.', flush=True)
        return audit

    t0 = _f3_time.monotonic()
    work = _F3_Path(globals().get('ROOT', '/kaggle/working'))
    inp = _F3_Path(globals().get('INPUT', '/kaggle/input'))
    sub = work / 'submission.csv'
    parent_bytes = None
    try:
        audit['selftest_pure'] = _f3_selftest()
        if not globals().get('PIPELINE_DONE') and not globals().get('IS_RERUN') and globals().get('COMMIT_MODE') == 'fast':
            audit['status'] = 'fast commit: pure self-test only, submission.csv unchanged'
            return audit
        if not sub.is_file():
            audit['status'] = 'skipped: submission.csv absent'
            return audit

        session_left = None
        if isinstance(globals().get('NB_T0'), (int, float)):
            session_left = _F3_SESSION_S - (_f3_time.time() - NB_T0)
        if session_left is not None and session_left < 300:
            audit['status'] = 'skipped: session-time guard'
            return audit
        allow_budget = _F3_BUDGET_S if session_left is None else min(_F3_BUDGET_S, session_left)

        asset_dir = _f3_find_assets(inp)
        ff, nets, audit['model'] = _f3_load(asset_dir)
        audit.update(
            assets=str(asset_dir),
            selftest=_f3_selftest(ff, nets),
            load_s=round(_f3_time.monotonic() - t0, 1),
        )
        ids, raw = _f3_read(sub)
        tp = (_F3_Path(globals()['COMP']) / 'test.parquet') if 'COMP' in globals() and (_F3_Path(globals()['COMP']) / 'test.parquet').is_file() else _f3_locate_test_parquet(inp)
        test_df = _f3_pd.read_parquet(
            tp,
            columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'ionization_mode', 'precursor_mz'],
        )
        specs = _f3_spectra(test_df)

        if globals().get('PIPELINE_DONE'):
            parent_bytes = sub.read_bytes()
            (work / 'submission_pre_fr325.csv').write_bytes(parent_bytes)
            audit['input_sha256'] = _f3_hashlib.sha256(parent_bytes).hexdigest()
            new, audit['counts'] = _f3_rerank(ids, raw, specs, ff, nets, _F3_W, budget_s=allow_budget)
            for m in ids:
                assert _f3_same(raw[m].split(';'), new[m].split(';')), m
            if any(new[m] != raw[m] for m in ids):
                _f3_write(sub, ids, new)
                ids2, back = _f3_read(sub)
                assert ids2 == ids and back == new, 'fr3to25: written file differs'
            audit.update(status='applied', output_sha256=_f3_sha(sub))
        else:
            dry = ids[:20]
            _, audit['dry_counts'] = _f3_rerank(dry, raw, specs, ff, nets, _F3_W, budget_s=min(300.0, allow_budget))
            audit['status'] = 'fast commit: dry run only, submission.csv unchanged'
    except Exception as exc:
        _f3_tb.print_exc()
        audit.update(status='parent list kept after an error', exception=repr(exc)[:500])
        try:
            if parent_bytes is not None and sub.is_file() and sub.read_bytes() != parent_bytes:
                sub.write_bytes(parent_bytes)
                audit['restored_parent_bytes'] = True
        except Exception as exc2:
            audit['restore_error'] = repr(exc2)[:300]
    audit['total_s'] = round(_f3_time.monotonic() - t0, 1)
    try:
        (work / 'fr3to25_audit.json').write_text(_f3_json.dumps(audit, indent=1, default=str), encoding='utf-8')
    except Exception:
        pass
    print('[fr3to25]', _f3_json.dumps({k: audit.get(k) for k in ('status', 'w', 'keep', 'n_models', 'counts', 'dry_counts', 'total_s', 'exception')}, default=str), flush=True)
    return audit


if globals().get('_F3_NOTEBOOK_RUN', True):
    _f3_audit = _f3_run_stage()
    if not globals().get('RUN_FR325_AFTER_P5', True) and callable(globals().get('_p5_tail_stage')):
        P5TAIL_AUDIT = _p5_tail_stage()