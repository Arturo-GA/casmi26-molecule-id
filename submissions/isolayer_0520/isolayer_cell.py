# ===== Protected isomer layer (private variant isolayer_0520, 3-Dec-2026), run after ICE+GL =====
# Inside every same-formula group of the final top 25, the members other than a library leader with a clear margin
# (engine lib_max > 0 and >= 0.05 above the second) are re-sorted in the slots they already hold by
# z(1/rank) + 2 z(IR2L); members outside the engine pool (no IR2L score) keep their slot. IR2L = LightGBM isomer ranker on the 80 casmi engine features + fr_pub + RDKit NP-likeness +
# bond-type / learned-cleavage / fragment-likelihood / structure-neighbour spectral-transfer signals, evaluated on
# leak-free benchmark panels (private study sigbench_20261202). Code and models: dataset casmi26-isolayer.
# Own process and time budget; any failure, timeout or check leaves submission.csv exactly as ICE+GL wrote it.
import glob as _il_glob, json as _il_json, os as _il_os, re as _il_re, shutil as _il_shutil, subprocess as _il_sp
import sys as _il_sys, time as _il_time
from pathlib import Path as _IlPath
import pandas as _il_pd

_IL = dict(status='not run')
_il_t0 = _il_time.time()
try:
    _il_hits = sorted(_il_glob.glob('/kaggle/input/**/casmi26-isolayer/code/isolayer_run.py', recursive=True), key=len)
    assert _il_hits, 'dataset casmi26-isolayer is not attached'
    _il_assets = _IlPath(_il_hits[0]).parent.parent
    _il_root = _IlPath(ROOT) if 'ROOT' in globals() else _IlPath('/kaggle/working')
    _il_sub = _il_root / 'submission.csv'
    _il_comp = _IlPath(COMP)
    _il_left = 8.75 * 3600 - (_il_time.time() - float(globals().get('NB_T0', _il_time.time()))) - 300.0
    _il_rerun = bool(globals().get('IS_RERUN', False))
    if not bool(globals().get('RUN_PIPELINE', True)):
        _IL['status'] = 'skipped: pipeline not run in this commit'
    elif not _il_sub.is_file():
        _IL['status'] = 'skipped: no submission.csv'
    elif _il_left < 20 * 60:
        _IL['status'] = f'skipped: only {_il_left / 60:.0f} min left'
    else:
        _il_budget = min(55 * 60.0, _il_left - 180.0)
        _il_deadline = _il_time.time() + _il_budget - 12 * 60.0      # engine stops starting molecules here
        _il_pre = _il_root / 'submission_pre_isolayer.csv'
        _il_shutil.copyfile(_il_sub, _il_pre)
        _il_out = _il_root / 'submission_isolayer.csv'
        _il_audit = _il_root / 'isolayer_audit.json'
        _il_cmd = [_il_sys.executable, '-B', str(_il_assets / 'code' / 'isolayer_run.py'), '--sub', str(_il_pre),
                   '--test', str(_il_comp / 'test.parquet'), '--train', str(_il_comp / 'train.parquet'),
                   '--out', str(_il_out), '--audit', str(_il_audit), '--assets', str(_il_assets),
                   '--work', str(_il_root / 'isolayer_work'), '--reuse-work', str(_il_root / 'work'),
                   '--deadline', str(_il_deadline),
                   '--processed-from', '' if _il_rerun else str(_il_root / 'frozen_candidate_evidence.parquet'),
                   '--max-mols', '0' if _il_rerun else '12']
        _IL['budget_s'] = round(_il_budget)
        # Fixed string-hash seed. The casmi engine labels a merged spectrum with its most frequent adduct and breaks
        # ties by set order, which otherwise changes from one process to the next (~1 % of the molecules). With
        # seed 0 the run is reproducible.
        _il_env = dict(_il_os.environ, PYTHONHASHSEED='0')
        _il_r = _il_sp.run(_il_cmd, timeout=_il_budget, cwd=str(_il_root), env=_il_env)
        _IL['returncode'] = _il_r.returncode
        if _il_audit.is_file():
            _il_a = _il_json.loads(_il_audit.read_text(encoding='utf-8'))
            _IL['runner'] = {k: _il_a.get(k) for k in ('status', 'molecules_with_groups', 'group_members', 'matched',
                                                       'engine', 'signals', 'layer', 'error')}
        if _il_r.returncode == 0 and _il_out.is_file():
            _il_b = _il_pd.read_csv(_il_pre, dtype=str, keep_default_na=False)
            _il_n = _il_pd.read_csv(_il_out, dtype=str, keep_default_na=False)
            assert list(_il_n.columns) == list(_il_b.columns), 'columns changed'
            assert _il_n.molecule_id.tolist() == _il_b.molecule_id.tolist(), 'molecule order changed'
            for _il_x, _il_y in zip(_il_b.iloc[:, 1], _il_n.iloc[:, 1]):
                _il_sx = sorted(s for s in _il_re.split('[; ]', _il_x) if s)
                _il_sy = sorted(s for s in _il_re.split('[; ]', _il_y) if s)
                assert _il_sx == _il_sy, 'candidate set changed'
            _il_os.replace(_il_out, _il_sub)
            _IL['status'] = 'written'
        else:
            _IL['status'] = 'runner wrote nothing; submission unchanged'
except _il_sp.TimeoutExpired:
    _IL['status'] = 'timeout; submission unchanged'
except Exception as _il_e:
    _IL['status'] = f'fallback, submission unchanged: {type(_il_e).__name__}: {str(_il_e)[:200]}'
_IL['seconds'] = round(_il_time.time() - _il_t0, 1)
print(f"[isolayer] {'scoring run' if globals().get('IS_RERUN') else 'commit run'}: {_il_json.dumps(_IL, default=str)}",
      flush=True)
